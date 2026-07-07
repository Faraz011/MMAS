"""5-fold CV + ablation grid for the dynamic MMAS model (final paper tables).

Runs GroupKFold(5) over songs for every ablation config, training on 4 folds
(with an inner 10%-of-songs validation split for early stopping) and
predicting the held-out fold. Every song therefore gets an honest
out-of-fold prediction. Data and MERT shards are loaded ONCE for all runs.

Configs:
  full_mert768   : CrossModalTCN + MERT-768 L7 + shape loss 0.5  (headline)
  no_shape       : same, shape loss 0                            (-shape)
  legacy_mert32  : CrossModalTCN + legacy 34 MERT cols + shape   (-MERT768)
  no_attn        : concat fusion instead of cross-attention      (-attention)
  acoustic_only  : Branch A alone                                (-symbolic)
  symbolic_only  : Branch B alone
  ridge_mert768  : frame-level Ridge on Branch A+B features      (linear baseline)

Resumable: per-config results are written to cv_results/<config>.json and
completed configs are skipped on restart.

Usage: PYTHONPATH=src python dynamic_cv.py [--only cfg1,cfg2]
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from mmas.models.student.tcn import BranchTCN

ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None, help="comma-separated subset of configs")
args = ap.parse_args()

RUN = Path("pipeline_results/20260401_223042")
OUTDIR = Path("cv_results")
OUTDIR.mkdir(exist_ok=True)
SEED = 42
WIN, STEP = 32, 4
EPOCHS, BATCH, LR, PATIENCE = 60, 64, 3e-4, 8
MERT_LAYER = 7
TARGETS = ["Arousal", "Valence", "Tension"]

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- metrics
def ccc_np(a, b):
    mx, my = a.mean(), b.mean()
    cov = np.mean((a - mx) * (b - my))
    d = a.var() + b.var() + (mx - my) ** 2
    return float(2 * cov / d) if d > 0 else 0.0


def block(yt, yp):
    return {"Pearson_r": round(float(pearsonr(yt, yp)[0]), 4),
            "Spearman_rho": round(float(spearmanr(yt, yp)[0]), 4),
            "CCC": round(ccc_np(yt, yp), 4),
            "RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4)}


def per_song(df, gt, pr, min_frames=20):
    rs = []
    for _, g in df.groupby("Song_ID"):
        if len(g) < min_frames or np.std(g[gt].values) < 1e-6:
            continue
        r = pearsonr(g[gt].values, g[pr].values)[0]
        if np.isfinite(r):
            rs.append(r)
    rs = np.array(rs)
    return {"mean_r": round(float(rs.mean()), 4), "median_r": round(float(np.median(rs)), 4),
            "pct_gt_0.35": round(float((rs > 0.35).mean() * 100), 1), "n_songs": int(len(rs))}


# ----------------------------------------------------------------- data (once)
print("[data] building dynamic frame table...")
t0 = time.time()
feat_df = pd.read_csv(RUN / "datasets" / "deam_dataset.csv")
ar = pd.read_csv("deam_dynamic_arousal.csv").set_index("song_id")
va = pd.read_csv("deam_dynamic_valence.csv").set_index("song_id")

rows = []
for song_id, g in feat_df.groupby("Song_ID"):
    if song_id not in ar.index:
        continue
    arow, vrow = ar.loc[song_id], va.loc[song_id]
    for ridx, r in g.iterrows():
        c = f"sample_{int(round(r.frametime * 1000))}ms"
        if c in arow.index and pd.notna(arow[c]) and pd.notna(vrow[c]):
            rows.append((song_id, ridx, r.frametime, float(arow[c]), float(vrow[c])))
idx_df = pd.DataFrame(rows, columns=["Song_ID", "row_idx", "frametime", "dyn_A", "dyn_V"])
print(f"    {len(idx_df)} frames / {idx_df.Song_ID.nunique()} songs ({time.time()-t0:.0f}s)")

meta = {"Song_ID", "Frame_Index", "Arousal", "Valence", "Tension", "frametime"}
acoustic_stat_cols = [c for c in feat_df.columns
                      if c not in meta and not c.startswith(("Symbolic_", "MERT_"))]
legacy_mert_cols = [c for c in feat_df.columns if c.startswith("MERT_")]
symbolic_cols = [c for c in feat_df.columns if c.startswith("Symbolic_")]

sub = feat_df.loc[idx_df.row_idx]
X_stats = sub[acoustic_stat_cols].values.astype(np.float32)
X_mert32 = sub[legacy_mert_cols].values.astype(np.float32)
X_symb = sub[symbolic_cols].values.astype(np.float32)
songs_all = idx_df.Song_ID.values
yA_raw, yV_raw = idx_df.dyn_A.values, idx_df.dyn_V.values

print("[data] loading MERT-768 layer", MERT_LAYER, "...")
song_arr = {}
for shard in sorted(Path("mert_features").glob("shard_*.npz")):
    with np.load(shard) as zf:
        for k in zf.files:
            song_arr[int(k)] = zf[k][MERT_LAYER]
X_m768 = np.zeros((len(idx_df), 768), dtype=np.float32)
ft = idx_df.frametime.values
for sid, g in idx_df.groupby("Song_ID"):
    if sid not in song_arr:
        continue
    arr = song_arr[sid]
    gi = g.index.to_numpy()
    fi = np.clip(np.round(ft[gi] / 0.5).astype(int), 0, len(arr) - 1)
    X_m768[gi] = arr[fi].astype(np.float32)
del song_arr
print(f"    MERT-768 aligned ({time.time()-t0:.0f}s)")


# ----------------------------------------------------------------- models
class DynTCN(nn.Module):
    """Configurable dynamic model: full / no_attn / single-branch."""

    def __init__(self, a_dim, b_dim, arch="full", hidden=64, heads=4, depth=3, dropout=0.15):
        super().__init__()
        self.arch = arch
        if arch != "symbolic_only":
            self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        if arch != "acoustic_only":
            self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        if arch == "full":
            self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
            fuse_in = hidden * 3
        elif arch == "no_attn":
            fuse_in = hidden * 2
        else:
            fuse_in = hidden
        self.fusion = nn.Sequential(nn.Linear(fuse_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, a, b):
        if self.arch == "acoustic_only":
            h = self.a_tcn(a)
        elif self.arch == "symbolic_only":
            h = self.b_tcn(b)
        elif self.arch == "no_attn":
            h = torch.cat([self.a_tcn(a), self.b_tcn(b)], dim=-1)
        else:
            h_a, h_b = self.a_tcn(a), self.b_tcn(b)
            attn, _ = self.cross(h_a, h_b, h_b, need_weights=False)
            h = torch.cat([h_a, attn, h_b], dim=-1)
        return self.head(self.fusion(h))


def ccc_loss(pred, target, eps=1e-8):
    pm, tm = pred.mean(dim=1, keepdim=True), target.mean(dim=1, keepdim=True)
    pv, tv = pred.var(dim=1), target.var(dim=1)
    cov = ((pred - pm) * (target - tm)).mean(dim=1)
    return (1 - 2 * cov / (pv + tv + (pm.squeeze(1) - tm.squeeze(1)) ** 2 + eps)).mean()


# ----------------------------------------------------------------- one fold
def build_windows(indices_by_song):
    w = []
    for rows_ in indices_by_song:
        for s in range(0, len(rows_) - WIN + 1, STEP):
            w.append(rows_[s:s + WIN])
    return np.array(w)


def song_rows(mask):
    out = []
    for _, g in idx_df[mask].groupby("Song_ID"):
        out.append(g.index.to_numpy())
    return out


def run_fold(cfg, tr_songs, te_songs, Y_all):
    torch.manual_seed(SEED)
    tr_mask = np.isin(songs_all, tr_songs)
    te_mask = np.isin(songs_all, te_songs)
    # inner val split for early stopping
    tr_song_list = np.array(sorted(set(tr_songs)))
    rng = np.random.RandomState(SEED)
    val_songs = rng.choice(tr_song_list, size=max(1, len(tr_song_list) // 10), replace=False)
    val_mask = np.isin(songs_all, val_songs)
    tr_mask = tr_mask & ~val_mask

    Xa = cfg["Xa"]; Xb = X_symb
    tr_idx = np.where(tr_mask)[0]

    def norm(mat):
        mu, sd = mat[tr_idx].mean(0), mat[tr_idx].std(0) + 1e-8
        return (mat - mu) / sd

    Xa_n, Xb_n = norm(Xa), norm(Xb)

    if cfg["arch"] == "ridge":
        Xf = np.hstack([Xa_n, Xb_n])
        preds = np.zeros((te_mask.sum(), 3), dtype=np.float32)
        for i in range(3):
            m = Ridge(alpha=1.0).fit(Xf[tr_idx], Y_all[tr_idx, i])
            preds[:, i] = m.predict(Xf[te_mask])
        return np.where(te_mask)[0], preds

    Xa_t = torch.from_numpy(Xa_n).to(dev)
    Xb_t = torch.from_numpy(Xb_n).to(dev)
    Y_t = torch.from_numpy(Y_all).to(dev)

    W_tr = torch.from_numpy(build_windows(song_rows(tr_mask))).to(dev)
    W_val = torch.from_numpy(build_windows(song_rows(val_mask))).to(dev)
    W_te = torch.from_numpy(build_windows(song_rows(te_mask))).to(dev)

    model = DynTCN(Xa.shape[1], Xb.shape[1], arch=cfg["arch"]).to(dev)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    mse = nn.MSELoss()
    sw = cfg["shape_weight"]

    def epoch_pass(W, train):
        order = torch.randperm(len(W), device=dev) if train else torch.arange(len(W), device=dev)
        tot, nb = 0.0, 0
        for s in range(0, len(W), BATCH):
            w = W[order[s:s + BATCH]]
            a, b, y = Xa_t[w], Xb_t[w], Y_t[w]
            if train:
                p = model(a, b)
                loss = mse(p, y) + (sw * ccc_loss(p, y) if sw > 0 else 0)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:
                with torch.no_grad():
                    p = model(a, b)
                    loss = mse(p, y) + (sw * ccc_loss(p, y) if sw > 0 else 0)
            tot += loss.item(); nb += 1
        return tot / max(nb, 1)

    best, best_state, wait = np.inf, None, PATIENCE
    for ep in range(EPOCHS):
        model.train(); epoch_pass(W_tr, True); sched.step()
        model.eval(); vl = epoch_pass(W_val, False)
        if vl < best - 1e-5:
            best, wait = vl, PATIENCE
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait -= 1
            if wait == 0:
                break
    model.load_state_dict(best_state)

    # overlap-averaged test predictions
    ps = np.zeros((len(idx_df), 3)); pc = np.zeros(len(idx_df))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(W_te), BATCH):
            w = W_te[s:s + BATCH]
            p = model(Xa_t[w], Xb_t[w]).cpu().numpy()
            wn = w.cpu().numpy()
            for bi in range(len(wn)):
                ps[wn[bi]] += p[bi]; pc[wn[bi]] += 1
    got = (pc > 0) & te_mask
    return np.where(got)[0], (ps[got] / pc[got, None]).astype(np.float32)


# ----------------------------------------------------------------- main loop
CONFIGS = {
    "full_mert768":  {"arch": "full",          "Xa_key": "m768", "shape_weight": 0.5},
    "no_shape":      {"arch": "full",          "Xa_key": "m768", "shape_weight": 0.0},
    "legacy_mert32": {"arch": "full",          "Xa_key": "m32",  "shape_weight": 0.5},
    "no_attn":       {"arch": "no_attn",       "Xa_key": "m768", "shape_weight": 0.5},
    "acoustic_only": {"arch": "acoustic_only", "Xa_key": "m768", "shape_weight": 0.5},
    "symbolic_only": {"arch": "symbolic_only", "Xa_key": "m768", "shape_weight": 0.5},
    "ridge_mert768": {"arch": "ridge",         "Xa_key": "m768", "shape_weight": 0.0},
}
XA = {"m768": np.hstack([X_m768, X_stats]),
      "m32": np.hstack([X_mert32, X_stats])}

only = set(args.only.split(",")) if args.only else None
uniq_songs = np.unique(songs_all)
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(uniq_songs, groups=uniq_songs))

for name, cfg in CONFIGS.items():
    if only and name not in only:
        continue
    out_file = OUTDIR / f"{name}.json"
    if out_file.exists():
        print(f"[skip] {name} (done)")
        continue
    print(f"[config] {name} ...", flush=True)
    cfg = dict(cfg); cfg["Xa"] = XA[cfg["Xa_key"]]

    # global target normalization must be fold-safe: use per-fold train stats
    oof = np.full((len(idx_df), 3), np.nan, dtype=np.float32)
    for fi, (tr_s, te_s) in enumerate(folds):
        tr_songs, te_songs = uniq_songs[tr_s], uniq_songs[te_s]
        tr_mask = np.isin(songs_all, tr_songs)
        a0, a1 = yA_raw[tr_mask].min(), yA_raw[tr_mask].max()
        v0, v1 = yV_raw[tr_mask].min(), yV_raw[tr_mask].max()
        yA = (yA_raw - a0) / (a1 - a0)
        yV = (yV_raw - v0) / (v1 - v0)
        Y_all = np.column_stack([yA, yV, yA - yV]).astype(np.float32)
        t1 = time.time()
        got_idx, preds = run_fold(cfg, tr_songs, te_songs, Y_all)
        oof[got_idx] = preds
        print(f"    fold {fi+1}/5 done ({time.time()-t1:.0f}s)", flush=True)

    ok = ~np.isnan(oof[:, 0])
    # reference normalization for metrics: global stats (labels are shared)
    a0, a1 = yA_raw.min(), yA_raw.max()
    v0, v1 = yV_raw.min(), yV_raw.max()
    Y_ref = np.column_stack([(yA_raw - a0) / (a1 - a0),
                             (yV_raw - v0) / (v1 - v0),
                             (yA_raw - a0) / (a1 - a0) - (yV_raw - v0) / (v1 - v0)])
    d = pd.DataFrame({"Song_ID": songs_all[ok]})
    res = {"config": {k: v for k, v in cfg.items() if k != "Xa"},
           "n_oof_frames": int(ok.sum()), "n_songs": int(len(np.unique(songs_all[ok]))),
           "metrics": {}}
    for i, t in enumerate(TARGETS):
        d[f"gt_{t}"], d[f"pr_{t}"] = Y_ref[ok, i], oof[ok, i]
        res["metrics"][t] = {"pooled": block(Y_ref[ok, i], oof[ok, i]),
                             "per_song_dynamic": per_song(d, f"gt_{t}", f"pr_{t}")}
    json.dump(res, open(out_file, "w"), indent=2)
    print(f"    saved {out_file}", flush=True)

print(f"ALL DONE in {(time.time()-t0)/60:.1f} min")
