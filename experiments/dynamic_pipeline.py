"""Dynamic (per-frame) MER pipeline for MMAS — honest protocol.

Fixes vs. the original pipeline:
- TRUE dynamic targets: DEAM per-0.5s arousal/valence annotations aligned to
  feature frames by frametime (the original broadcast one static value per song).
- TRUE temporal modeling: 16-frame windows (8 s), per-timestep predictions
  (the original trained on single frames, T=1).
- TRUE modality split: Branch A = MERT + acoustic (+vocal), Branch B = the 10
  symbolic features (the original cut mid-acoustic at column 61). frametime is
  excluded (time-position leak).
- Honest protocol: songs split 70/10/20 train/val/test BEFORE training;
  early stopping on val; all metrics on test songs only.
- No KD (teachers were diagnosed as non-transferable memorizers).

Outputs: dynamic_results.json, dynamic_test_predictions.csv, dynamic_model.pt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

from mmas.models.student.tcn import BranchTCN

ap = argparse.ArgumentParser()
ap.add_argument("--win", type=int, default=16)
ap.add_argument("--step", type=int, default=4)
ap.add_argument("--shape-weight", type=float, default=0.0,
                help="weight of per-window (1-CCC) shape loss added to MSE")
ap.add_argument("--prefix", default="dynamic", help="output file prefix")
ap.add_argument("--mert-layer", type=int, default=None,
                help="if set, replace the 34 legacy MERT columns with 768-dim "
                     "MERT-v1-95M hidden states of this layer (from mert_features/)")
ap.add_argument("--hidden", type=int, default=64)
args = ap.parse_args()

RUN = Path("pipeline_results/20260401_223042")
WIN, STEP = args.win, args.step
SEED = 42
EPOCHS, BATCH, LR, PATIENCE = 60, 64, 3e-4, 8
TARGETS = ["Arousal", "Valence", "Tension"]

torch.manual_seed(SEED)
np.random.seed(SEED)


def ccc(a, b):
    mx, my = a.mean(), b.mean()
    cov = np.mean((a - mx) * (b - my))
    d = a.var() + b.var() + (mx - my) ** 2
    return float(2 * cov / d) if d > 0 else 0.0


def block(yt, yp):
    return {"Pearson_r": round(float(pearsonr(yt, yp)[0]), 4),
            "Spearman_rho": round(float(spearmanr(yt, yp)[0]), 4),
            "CCC": round(ccc(yt, yp), 4),
            "RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
            "n_frames": int(len(yt))}


def per_song_stats(df, gt_col, pred_col, min_frames=20):
    rs, rmses = [], []
    for _, g in df.groupby("Song_ID"):
        if len(g) < min_frames or np.std(g[gt_col].values) < 1e-6:
            continue
        r = pearsonr(g[gt_col].values, g[pred_col].values)[0]
        if np.isfinite(r):
            rs.append(r)
            rmses.append(np.sqrt(np.mean((g[gt_col].values - g[pred_col].values) ** 2)))
    rs = np.array(rs)
    return {"mean_r": round(float(rs.mean()), 4), "median_r": round(float(np.median(rs)), 4),
            "std_r": round(float(rs.std()), 4),
            "pct_songs_r_gt_0.35": round(float((rs > 0.35).mean() * 100), 1),
            "mean_rmse": round(float(np.mean(rmses)), 4), "n_songs": int(len(rs))}


# ------------------------------------------------------------------ data
print("[1/6] Building dynamic dataset (features x per-frame annotations)...")
t0 = time.time()
feat_df = pd.read_csv(RUN / "datasets" / "deam_dataset.csv")
ar = pd.read_csv("deam_dynamic_arousal.csv").set_index("song_id")
va = pd.read_csv("deam_dynamic_valence.csv").set_index("song_id")

# annotation column name for a frametime in seconds
def ann_col(t):
    return f"sample_{int(round(t * 1000))}ms"

frames = []
for song_id, g in feat_df.groupby("Song_ID"):
    if song_id not in ar.index:
        continue
    arow, vrow = ar.loc[song_id], va.loc[song_id]
    for _, row in g.iterrows():
        c = ann_col(row["frametime"])
        if c in arow.index and pd.notna(arow[c]) and pd.notna(vrow[c]):
            frames.append((song_id, row.name, float(arow[c]), float(vrow[c])))

idx_df = pd.DataFrame(frames, columns=["Song_ID", "row_idx", "dyn_A", "dyn_V"])
print(f"    {len(idx_df)} aligned frames, {idx_df.Song_ID.nunique()} songs "
      f"({time.time()-t0:.0f}s)")

meta_cols = {"Song_ID", "Frame_Index", "Arousal", "Valence", "Tension", "frametime"}
acoustic_cols = [c for c in feat_df.columns
                 if c not in meta_cols and not c.startswith("Symbolic_")]
symbolic_cols = [c for c in feat_df.columns if c.startswith("Symbolic_")]
print(f"    Branch A (acoustic): {len(acoustic_cols)} | Branch B (symbolic): {len(symbolic_cols)}")

sub = feat_df.loc[idx_df.row_idx]
Xa_all = sub[acoustic_cols].values.astype(np.float32)
Xb_all = sub[symbolic_cols].values.astype(np.float32)
songs_all = idx_df.Song_ID.values
yA_raw, yV_raw = idx_df.dyn_A.values, idx_df.dyn_V.values

if args.mert_layer is not None:
    print(f"    swapping legacy MERT columns for MERT-768 layer {args.mert_layer}...")
    song_arr = {}
    for shard in sorted(Path("mert_features").glob("shard_*.npz")):
        with np.load(shard) as zf:
            for k in zf.files:
                song_arr[int(k)] = zf[k][args.mert_layer]  # [n_frames, 768] fp16
    ft = sub["frametime"].values
    M = np.zeros((len(idx_df), 768), dtype=np.float32)
    ok = np.zeros(len(idx_df), dtype=bool)
    for sid, g in idx_df.groupby("Song_ID"):
        if sid not in song_arr:
            continue
        arr = song_arr[sid]
        gi = g.index.to_numpy()
        fi = np.clip(np.round(ft[gi] / 0.5).astype(int), 0, len(arr) - 1)
        M[gi] = arr[fi].astype(np.float32)
        ok[gi] = True
    del song_arr
    keep = np.where(ok)[0]
    legacy_mert = [c for c in acoustic_cols if c.startswith("MERT_")]
    other_acoustic = [i for i, c in enumerate(acoustic_cols) if not c.startswith("MERT_")]
    Xa_all = np.hstack([M, Xa_all[:, other_acoustic]])
    acoustic_cols = [f"MERT768_{i}" for i in range(768)] + \
                    [c for c in acoustic_cols if not c.startswith("MERT_")]
    if len(keep) < len(idx_df):
        print(f"    dropping {len(idx_df)-len(keep)} frames without MERT coverage")
        idx_df = idx_df.iloc[keep].reset_index(drop=True)
        Xa_all, Xb_all = Xa_all[keep], Xb_all[keep]
        songs_all, yA_raw, yV_raw = songs_all[keep], yA_raw[keep], yV_raw[keep]
    print(f"    Branch A now {Xa_all.shape[1]} dims "
          f"(768 MERT + {len(other_acoustic)} acoustic stats)")

# ------------------------------------------------------------------ split
print("[2/6] Song-level split 70/10/20 (train/val/test)...")
uniq = np.unique(songs_all)
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_i, test_i = next(gss1.split(Xa_all, groups=songs_all))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_rel, val_rel = next(gss2.split(Xa_all[trval_i], groups=songs_all[trval_i]))
tr_i, val_i = trval_i[tr_rel], trval_i[val_rel]
print(f"    songs: train {len(np.unique(songs_all[tr_i]))} / "
      f"val {len(np.unique(songs_all[val_i]))} / test {len(np.unique(songs_all[test_i]))}")

# normalize targets to [0,1] with TRAIN stats
a_min, a_max = yA_raw[tr_i].min(), yA_raw[tr_i].max()
v_min, v_max = yV_raw[tr_i].min(), yV_raw[tr_i].max()
yA = (yA_raw - a_min) / (a_max - a_min)
yV = (yV_raw - v_min) / (v_max - v_min)
Y_all = np.column_stack([yA, yV, yA - yV]).astype(np.float32)

# standardize features with TRAIN stats
def std_fit(mat, idx):
    mu, sd = mat[idx].mean(0), mat[idx].std(0) + 1e-8
    return (mat - mu) / sd

Xa_all = std_fit(Xa_all, tr_i)
Xb_all = std_fit(Xb_all, tr_i)

# ------------------------------------------------------------------ windows
print("[3/6] Building 16-frame windows (step 4)...")
pos_in_all = np.empty(len(idx_df), dtype=np.int64)  # row order within dataset
pos_in_all[:] = np.arange(len(idx_df))
windows = {"train": [], "val": [], "test": []}
split_of = np.empty(len(idx_df), dtype=object)
split_of[tr_i], split_of[val_i], split_of[test_i] = "train", "val", "test"

for song_id, g in idx_df.groupby("Song_ID"):
    rows = g.index.to_numpy()          # positions in the aligned arrays
    sp = split_of[rows[0]]
    for s in range(0, len(rows) - WIN + 1, STEP):
        windows[sp].append(rows[s:s + WIN])
for k in windows:
    windows[k] = np.array(windows[k])
print(f"    windows: train {len(windows['train'])} / val {len(windows['val'])} / "
      f"test {len(windows['test'])}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"    device: {dev}")
Xa_t = torch.from_numpy(Xa_all).to(dev)
Xb_t = torch.from_numpy(Xb_all).to(dev)
Y_t = torch.from_numpy(Y_all).to(dev)


# ------------------------------------------------------------------ model
class DynamicCrossModalTCN(nn.Module):
    """Windowed cross-modal TCN with per-timestep predictions.

    Same building blocks as the paper (BranchTCN encoders + cross-attention,
    acoustic=query / symbolic=key,value) but operating on real 16-frame
    sequences and emitting one [A,V,T] triple per frame.
    """

    def __init__(self, a_dim, b_dim, hidden=64, heads=4, depth=3, dropout=0.15):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, a, b, return_attn=False):
        h_a, h_b = self.a_tcn(a), self.b_tcn(b)
        attn_out, attn_w = self.cross(h_a, h_b, h_b, need_weights=return_attn)
        fused = self.fusion(torch.cat([h_a, attn_out, h_b], dim=-1))
        pred = self.head(fused)            # [B, T, 3] — per-timestep
        return (pred, attn_w) if return_attn else pred


model = DynamicCrossModalTCN(len(acoustic_cols), len(symbolic_cols), hidden=args.hidden).to(dev)
n_params = sum(p.numel() for p in model.parameters())
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
mse = nn.MSELoss()


def ccc_loss(pred, target, eps=1e-8):
    """Mean (1 - CCC) across batch and targets, CCC over the time axis.

    Pushes the model to match each window's temporal SHAPE, which plain MSE
    barely rewards (within-song variance << between-song variance).
    """
    pm, tm = pred.mean(dim=1, keepdim=True), target.mean(dim=1, keepdim=True)
    pv, tv = pred.var(dim=1), target.var(dim=1)
    cov = ((pred - pm) * (target - tm)).mean(dim=1)
    ccc_bt = 2 * cov / (pv + tv + (pm.squeeze(1) - tm.squeeze(1)) ** 2 + eps)
    return (1 - ccc_bt).mean()
print(f"[4/6] Training DynamicCrossModalTCN ({n_params:,} params)...")

W_tr = torch.from_numpy(windows["train"]).to(dev)
W_val = torch.from_numpy(windows["val"]).to(dev)


def run_windows(W, train=False):
    """Forward all windows; returns loss avg (train) or preds (eval)."""
    outs = []
    tot, nb = 0.0, 0
    order = torch.randperm(len(W), device=dev) if train else torch.arange(len(W), device=dev)
    for s in range(0, len(W), BATCH):
        w = W[order[s:s + BATCH]]
        a, b, y = Xa_t[w], Xb_t[w], Y_t[w]
        if train:
            pred = model(a, b)
            loss = mse(pred, y)
            if args.shape_weight > 0:
                loss = loss + args.shape_weight * ccc_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        else:
            with torch.no_grad():
                p = model(a, b)
                l = mse(p, y)
                if args.shape_weight > 0:
                    l = l + args.shape_weight * ccc_loss(p, y)
                outs.append(l.item())
    return tot / nb if train else float(np.mean(outs))


best_val, best_state, patience_left = np.inf, None, PATIENCE
for epoch in range(EPOCHS):
    model.train()
    tr_loss = run_windows(W_tr, train=True)
    sched.step()
    model.eval()
    val_loss = run_windows(W_val)
    marker = ""
    if val_loss < best_val - 1e-5:
        best_val, patience_left = val_loss, PATIENCE
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        marker = " *"
    else:
        patience_left -= 1
    print(f"    epoch {epoch+1:3d}  train {tr_loss:.5f}  val {val_loss:.5f}{marker}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    if patience_left == 0:
        print(f"    early stop at epoch {epoch+1} (best val {best_val:.5f})")
        break

model.load_state_dict(best_state)
torch.save({"model": model.state_dict(), "acoustic_cols": acoustic_cols,
            "symbolic_cols": symbolic_cols,
            "target_norm": {"a": [float(a_min), float(a_max)], "v": [float(v_min), float(v_max)]}},
           f"{args.prefix}_model.pt")

# ------------------------------------------------------------------ test predictions
print("[5/6] Predicting test songs (overlap-averaged windows)...")
model.eval()
pred_sum = np.zeros((len(idx_df), 3), dtype=np.float64)
pred_cnt = np.zeros(len(idx_df), dtype=np.int64)
W_te = torch.from_numpy(windows["test"]).to(dev)
with torch.no_grad():
    for s in range(0, len(W_te), BATCH):
        w = W_te[s:s + BATCH]
        p = model(Xa_t[w], Xb_t[w]).cpu().numpy()
        w_np = w.cpu().numpy()
        for bi in range(len(w_np)):
            pred_sum[w_np[bi]] += p[bi]
            pred_cnt[w_np[bi]] += 1
covered = pred_cnt > 0
preds = np.zeros_like(pred_sum)
preds[covered] = pred_sum[covered] / pred_cnt[covered, None]

test_mask = np.zeros(len(idx_df), dtype=bool)
test_mask[test_i] = True
eval_mask = test_mask & covered

out_df = pd.DataFrame({
    "Song_ID": songs_all[eval_mask],
    "GT_Arousal": Y_all[eval_mask, 0], "GT_Valence": Y_all[eval_mask, 1],
    "GT_Tension": Y_all[eval_mask, 2],
    "Pred_Arousal": preds[eval_mask, 0], "Pred_Valence": preds[eval_mask, 1],
    "Pred_Tension": preds[eval_mask, 2],
})
out_df.to_csv(f"{args.prefix}_test_predictions.csv", index=False)

# ------------------------------------------------------------------ baseline + metrics
print("[6/6] Ridge baseline + metrics...")
Xfull = np.hstack([Xa_all, Xb_all])
results = {"protocol": "DEAM dynamic per-0.5s annotations; songs split 70/10/20 "
                       "before training; test = unseen songs; windows 16/4 "
                       "overlap-averaged; no KD; frametime excluded",
           "config": {"win": WIN, "step": STEP, "shape_weight": args.shape_weight},
           "model": {"params": int(n_params), "epochs_trained": epoch + 1,
                     "best_val_mse": round(best_val, 6)},
           "student": {}, "ridge_baseline": {}}

for i, t in enumerate(TARGETS):
    yt, yp = out_df[f"GT_{t}"].values, out_df[f"Pred_{t}"].values
    results["student"][t] = {"pooled": block(yt, yp),
                             "per_song_dynamic": per_song_stats(out_df, f"GT_{t}", f"Pred_{t}")}

for i, t in enumerate(TARGETS):
    r = Ridge(alpha=1.0).fit(Xfull[tr_i], Y_all[tr_i, i])
    bp = r.predict(Xfull[eval_mask])
    bdf = pd.DataFrame({"Song_ID": songs_all[eval_mask],
                        "y_true": Y_all[eval_mask, i], "y_pred": bp})
    results["ridge_baseline"][t] = {"pooled": block(bdf["y_true"].values, bdf["y_pred"].values),
                                    "per_song_dynamic": per_song_stats(bdf, "y_true", "y_pred")}

json.dump(results, open(f"{args.prefix}_results.json", "w"), indent=2)
print(json.dumps(results, indent=2))
print(f"Done in {(time.time()-t0)/60:.1f} min")
