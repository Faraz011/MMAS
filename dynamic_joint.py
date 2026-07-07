"""Joint DEAM+PMEmo dynamic training in a shared, self-extracted feature space.

Feature space (identical for both datasets, no legacy-alignment doubts):
  Branch A: MERT-v1-95M layer-7 embeddings (768) — ours, from raw audio
  Branch B: 10 MMAS symbolic features         — ours, Basic Pitch + chroma

Targets: dataset-native dynamic annotations on the 0.5 s grid
  DEAM  : per-0.5s averaged annotations (15.0 s ... clip end)
  PMEmo : per-0.5s mean annotations (15.5 s ... clip end), already [0,1]
Each dataset's targets are min-max normalized to [0,1] with TRAIN-fold stats.

Song IDs are dataset-prefixed (D_*, P_*) — fixes the 572-ID collision bug.

Usage:
  PYTHONPATH=src python dynamic_joint.py --datasets deam,pmemo
  PYTHONPATH=src python dynamic_joint.py --datasets deam   (same-space reference)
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
from sklearn.model_selection import GroupShuffleSplit

from mmas.models.student.tcn import BranchTCN

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", default="deam,pmemo")
ap.add_argument("--win", type=int, default=32)
ap.add_argument("--step", type=int, default=4)
ap.add_argument("--shape-weight", type=float, default=0.5)
ap.add_argument("--prefix", default=None)
args = ap.parse_args()
DATASETS = args.datasets.split(",")
PREFIX = args.prefix or ("joint_" + "_".join(DATASETS))

RUN = Path("pipeline_results/20260401_223042")
SEED, MERT_LAYER = 42, 7
WIN, STEP = args.win, args.step
EPOCHS, BATCH, LR, PATIENCE = 60, 64, 3e-4, 8
TARGETS = ["Arousal", "Valence", "Tension"]
SYMB = ["Symbolic_NoteD", "Symbolic_Harm_ModRatio", "Symbolic_Diss",
        "Symbolic_BeatEnt", "Symbolic_TempoVar", "Symbolic_PitchMean",
        "Symbolic_Slope", "Symbolic_Range", "Symbolic_MajorW", "Symbolic_KeyClarity"]

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load_mert(dirname):
    arrs = {}
    for shard in sorted(Path(dirname).glob("shard_*.npz")):
        with np.load(shard) as zf:
            for k in zf.files:
                arrs[int(k)] = zf[k][MERT_LAYER]
    return arrs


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
    if len(rs) == 0:
        return {"n_songs": 0}
    return {"mean_r": round(float(rs.mean()), 4), "median_r": round(float(np.median(rs)), 4),
            "pct_gt_0.35": round(float((rs > 0.35).mean() * 100), 1), "n_songs": int(len(rs))}


# ------------------------------------------------------------------ build frames
print("[1/5] Building joint frame table...")
t0 = time.time()
tables = []

if "deam" in DATASETS:
    feat_df = pd.read_csv(RUN / "datasets" / "deam_dataset.csv",
                          usecols=["Song_ID", "frametime"] + SYMB)
    ar = pd.read_csv("deam_dynamic_arousal.csv").set_index("song_id")
    va = pd.read_csv("deam_dynamic_valence.csv").set_index("song_id")
    mert = load_mert("mert_features")
    rows, feats_m, feats_s = [], [], []
    for song_id, g in feat_df.groupby("Song_ID"):
        if song_id not in ar.index or song_id not in mert:
            continue
        arow, vrow = ar.loc[song_id], va.loc[song_id]
        arr = mert[song_id]
        for _, r in g.iterrows():
            c = f"sample_{int(round(r.frametime * 1000))}ms"
            fi = int(round(r.frametime / 0.5))
            if c in arow.index and pd.notna(arow[c]) and pd.notna(vrow[c]) and fi < len(arr):
                rows.append((f"D_{song_id}", "DEAM", float(arow[c]), float(vrow[c])))
                feats_m.append(arr[fi].astype(np.float32))
                feats_s.append(r[SYMB].values.astype(np.float32))
    t = pd.DataFrame(rows, columns=["Song_ID", "Dataset", "rawA", "rawV"])
    tables.append((t, np.array(feats_m), np.array(feats_s)))
    del mert
    print(f"    DEAM: {len(t)} frames / {t.Song_ID.nunique()} songs")

if "pmemo" in DATASETS:
    ann = pd.read_csv("PMEmo2019/PMEmo2019/annotations/dynamic_annotations.csv")
    symb = pd.read_csv("pmemo_symbolic.csv")
    symb["key"] = symb.musicId.astype(int).astype(str) + "_" + symb.frametime.round(1).astype(str)
    symb_map = dict(zip(symb["key"], symb[SYMB].values.astype(np.float32)))
    mert = load_mert("mert_features_pmemo")
    rows, feats_m, feats_s = [], [], []
    for _, r in ann.iterrows():
        mid = int(r.musicId)
        if mid not in mert:
            continue
        fi = int(round(r.frameTime / 0.5))
        arr = mert[mid]
        key = f"{mid}_{round(r.frameTime, 1)}"
        if fi < len(arr) and key in symb_map:
            rows.append((f"P_{mid}", "PMEmo", float(r["Arousal(mean)"]), float(r["Valence(mean)"])))
            feats_m.append(arr[fi].astype(np.float32))
            feats_s.append(symb_map[key])
    t = pd.DataFrame(rows, columns=["Song_ID", "Dataset", "rawA", "rawV"])
    tables.append((t, np.array(feats_m), np.array(feats_s)))
    del mert
    print(f"    PMEmo: {len(t)} frames / {t.Song_ID.nunique()} songs")

idx_df = pd.concat([t for t, _, _ in tables], ignore_index=True)
Xa_all = np.vstack([m for _, m, _ in tables])
Xb_all = np.vstack([s for _, _, s in tables])
songs_all = idx_df.Song_ID.values
print(f"    joint: {len(idx_df)} frames / {idx_df.Song_ID.nunique()} songs "
      f"({time.time()-t0:.0f}s)")

# ------------------------------------------------------------------ split + norm
print("[2/5] Split 70/10/20 by song...")
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_i, test_i = next(gss1.split(Xa_all, groups=songs_all))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_rel, val_rel = next(gss2.split(Xa_all[trval_i], groups=songs_all[trval_i]))
tr_i, val_i = trval_i[tr_rel], trval_i[val_rel]
print(f"    songs: train {idx_df.Song_ID.iloc[tr_i].nunique()} / "
      f"val {idx_df.Song_ID.iloc[val_i].nunique()} / test {idx_df.Song_ID.iloc[test_i].nunique()}")

# per-dataset target normalization with train stats
yA = np.zeros(len(idx_df), dtype=np.float32)
yV = np.zeros(len(idx_df), dtype=np.float32)
tr_mask_all = np.zeros(len(idx_df), dtype=bool)
tr_mask_all[tr_i] = True
for ds in idx_df.Dataset.unique():
    m = (idx_df.Dataset == ds).values
    mt = m & tr_mask_all
    a0, a1 = idx_df.rawA[mt].min(), idx_df.rawA[mt].max()
    v0, v1 = idx_df.rawV[mt].min(), idx_df.rawV[mt].max()
    yA[m] = (idx_df.rawA[m] - a0) / (a1 - a0)
    yV[m] = (idx_df.rawV[m] - v0) / (v1 - v0)
Y_all = np.column_stack([yA, yV, yA - yV]).astype(np.float32)


def norm(mat):
    mu, sd = mat[tr_i].mean(0), mat[tr_i].std(0) + 1e-8
    return (mat - mu) / sd

Xa_all, Xb_all = norm(Xa_all), norm(Xb_all)

# ------------------------------------------------------------------ windows
print("[3/5] Building windows...")
windows = {"train": [], "val": [], "test": []}
split_of = np.empty(len(idx_df), dtype=object)
split_of[tr_i], split_of[val_i], split_of[test_i] = "train", "val", "test"
for song_id, g in idx_df.groupby("Song_ID"):
    rows_ = g.index.to_numpy()
    sp = split_of[rows_[0]]
    for s in range(0, len(rows_) - WIN + 1, STEP):
        windows[sp].append(rows_[s:s + WIN])
for k in windows:
    windows[k] = np.array(windows[k])
print(f"    windows: train {len(windows['train'])} / val {len(windows['val'])} / "
      f"test {len(windows['test'])}")

Xa_t = torch.from_numpy(Xa_all).to(dev)
Xb_t = torch.from_numpy(Xb_all).to(dev)
Y_t = torch.from_numpy(Y_all).to(dev)


class DynJoint(nn.Module):
    def __init__(self, a_dim, b_dim, hidden=64, heads=4, depth=3, dropout=0.15):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, a, b):
        h_a, h_b = self.a_tcn(a), self.b_tcn(b)
        attn, _ = self.cross(h_a, h_b, h_b, need_weights=False)
        return self.head(self.fusion(torch.cat([h_a, attn, h_b], dim=-1)))


def ccc_loss(pred, target, eps=1e-8):
    pm, tm = pred.mean(dim=1, keepdim=True), target.mean(dim=1, keepdim=True)
    pv, tv = pred.var(dim=1), target.var(dim=1)
    cov = ((pred - pm) * (target - tm)).mean(dim=1)
    return (1 - 2 * cov / (pv + tv + (pm.squeeze(1) - tm.squeeze(1)) ** 2 + eps)).mean()


model = DynJoint(Xa_all.shape[1], Xb_all.shape[1]).to(dev)
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
mse = nn.MSELoss()
print(f"[4/5] Training ({sum(p.numel() for p in model.parameters()):,} params)...")

W = {k: torch.from_numpy(v).to(dev) for k, v in windows.items()}


def epoch_pass(Wt, train):
    order = torch.randperm(len(Wt), device=dev) if train else torch.arange(len(Wt), device=dev)
    tot, nb = 0.0, 0
    for s in range(0, len(Wt), BATCH):
        w = Wt[order[s:s + BATCH]]
        a, b, y = Xa_t[w], Xb_t[w], Y_t[w]
        if train:
            p = model(a, b)
            loss = mse(p, y) + args.shape_weight * ccc_loss(p, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        else:
            with torch.no_grad():
                p = model(a, b)
                loss = mse(p, y) + args.shape_weight * ccc_loss(p, y)
        tot += loss.item(); nb += 1
    return tot / max(nb, 1)


best, best_state, wait = np.inf, None, PATIENCE
for ep in range(EPOCHS):
    model.train(); trl = epoch_pass(W["train"], True); sched.step()
    model.eval(); vl = epoch_pass(W["val"], False)
    mark = ""
    if vl < best - 1e-5:
        best, wait, mark = vl, PATIENCE, " *"
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        wait -= 1
    print(f"    epoch {ep+1:3d}  train {trl:.5f}  val {vl:.5f}{mark}  ({time.time()-t0:.0f}s)",
          flush=True)
    if wait == 0:
        break
model.load_state_dict(best_state)
torch.save({"model": model.state_dict()}, f"{PREFIX}_model.pt")

# ------------------------------------------------------------------ test + metrics
print("[5/5] Test predictions + metrics...")
ps = np.zeros((len(idx_df), 3)); pc = np.zeros(len(idx_df))
model.eval()
with torch.no_grad():
    for s in range(0, len(W["test"]), BATCH):
        w = W["test"][s:s + BATCH]
        p = model(Xa_t[w], Xb_t[w]).cpu().numpy()
        wn = w.cpu().numpy()
        for bi in range(len(wn)):
            ps[wn[bi]] += p[bi]; pc[wn[bi]] += 1
got = pc > 0
preds = np.zeros_like(ps); preds[got] = ps[got] / pc[got, None]

test_mask = np.zeros(len(idx_df), dtype=bool); test_mask[test_i] = True
em = test_mask & got
d = pd.DataFrame({"Song_ID": songs_all[em], "Dataset": idx_df.Dataset.values[em]})
results = {"protocol": f"joint {DATASETS}; shared feature space MERT768-L7 + 10 symbolic; "
                       f"70/10/20 song split; win {WIN}/{STEP}; shape {args.shape_weight}",
           "overall": {}, "by_dataset": {}}
for i, t in enumerate(TARGETS):
    d[f"gt_{t}"], d[f"pr_{t}"] = Y_all[em, i], preds[em, i]
    results["overall"][t] = {"pooled": block(Y_all[em, i], preds[em, i]),
                             "per_song_dynamic": per_song(d, f"gt_{t}", f"pr_{t}")}
for ds in d.Dataset.unique():
    sub = d[d.Dataset == ds]
    results["by_dataset"][ds] = {
        t: {"pooled": block(sub[f"gt_{t}"].values, sub[f"pr_{t}"].values),
            "per_song_dynamic": per_song(sub, f"gt_{t}", f"pr_{t}")}
        for t in TARGETS}
d.to_csv(f"{PREFIX}_test_predictions.csv", index=False)
json.dump(results, open(f"{PREFIX}_results.json", "w"), indent=2)
print(json.dumps(results["by_dataset"] if len(DATASETS) > 1 else results["overall"], indent=2))
print(f"Done in {(time.time()-t0)/60:.1f} min")
