"""Select the best MERT layer for dynamic emotion — using TRAIN songs only.

For each of the 13 MERT hidden-state layers: ridge probe from the 768-dim
frame embedding to the dynamic arousal/valence targets, evaluated on a
held-out subset OF THE TRAINING SONGS (the final test songs are never touched
so the layer choice cannot overfit the benchmark).

Output: mert_layer_probe.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

RUN = Path("pipeline_results/20260401_223042")
MERT_DIR = Path("mert_features")
SEED = 42

print("[1/3] Rebuilding dynamic frame table...")
feat_df = pd.read_csv(RUN / "datasets" / "deam_dataset.csv", usecols=["Song_ID", "frametime"])
ar = pd.read_csv("deam_dynamic_arousal.csv").set_index("song_id")
va = pd.read_csv("deam_dynamic_valence.csv").set_index("song_id")

rows = []
for song_id, g in feat_df.groupby("Song_ID"):
    if song_id not in ar.index:
        continue
    arow, vrow = ar.loc[song_id], va.loc[song_id]
    for _, r in g.iterrows():
        c = f"sample_{int(round(r.frametime * 1000))}ms"
        if c in arow.index and pd.notna(arow[c]) and pd.notna(vrow[c]):
            rows.append((song_id, r.frametime, float(arow[c]), float(vrow[c])))
idx = pd.DataFrame(rows, columns=["Song_ID", "frametime", "A", "V"])
print(f"    {len(idx)} frames / {idx.Song_ID.nunique()} songs")

# same outer split as dynamic_pipeline: 20% test NEVER touched here
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_i, test_i = next(gss1.split(idx, groups=idx.Song_ID.values))
pool = idx.iloc[trval_i].reset_index(drop=True)

# probe split within the training pool
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
ptr, pte = next(gss2.split(pool, groups=pool.Song_ID.values))
print(f"    probe: {pool.Song_ID.iloc[ptr].nunique()} train songs / "
      f"{pool.Song_ID.iloc[pte].nunique()} eval songs (test set untouched)")

print("[2/3] Loading MERT shards...")
song_arr = {}
for shard in sorted(MERT_DIR.glob("shard_*.npz")):
    with np.load(shard) as zf:
        for k in zf.files:
            song_arr[int(k)] = zf[k]  # [13, n_frames, 768] float16
print(f"    {len(song_arr)} songs loaded")

need = pool.Song_ID.unique()
missing = [s for s in need if s not in song_arr]
if missing:
    print(f"    [WARN] {len(missing)} songs missing from shards; dropping")
    keep = pool.Song_ID.isin(song_arr.keys()).values
    remap = np.zeros(len(pool), dtype=bool); remap[:] = keep
    ptr = np.array([i for i in ptr if keep[i]])
    pte = np.array([i for i in pte if keep[i]])

frame_idx = np.round(pool.frametime.values / 0.5).astype(int)

print("[3/3] Probing 13 layers...")
results = {}
yA, yV = pool.A.values, pool.V.values
for L in range(13):
    X = np.zeros((len(pool), 768), dtype=np.float32)
    ok = np.zeros(len(pool), dtype=bool)
    for sid, g in pool.groupby("Song_ID"):
        if sid not in song_arr:
            continue
        arr = song_arr[sid][L]  # [n_frames, 768]
        gi = g.index.to_numpy()
        fi = np.clip(frame_idx[gi], 0, len(arr) - 1)
        X[gi] = arr[fi].astype(np.float32)
        ok[gi] = True
    tr = np.array([i for i in ptr if ok[i]])
    te = np.array([i for i in pte if ok[i]])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xn = (X - mu) / sd
    layer_res = {}
    for tname, y in [("Arousal", yA), ("Valence", yV)]:
        m = Ridge(alpha=10.0).fit(Xn[tr], y[tr])
        p = m.predict(Xn[te])
        pooled_r = float(pearsonr(y[te], p)[0])
        d = pd.DataFrame({"Song_ID": pool.Song_ID.values[te], "gt": y[te], "pr": p})
        rs = []
        for _, g in d.groupby("Song_ID"):
            if len(g) >= 20 and np.std(g["gt"].values) > 1e-6:
                r = pearsonr(g["gt"].values, g["pr"].values)[0]
                if np.isfinite(r):
                    rs.append(r)
        layer_res[tname] = {"pooled_r": round(pooled_r, 4),
                            "per_song_mean_r": round(float(np.mean(rs)), 4)}
    results[f"layer_{L}"] = layer_res
    print(f"    L{L:2d}  A: pooled {layer_res['Arousal']['pooled_r']:.3f} "
          f"per-song {layer_res['Arousal']['per_song_mean_r']:.3f} | "
          f"V: pooled {layer_res['Valence']['pooled_r']:.3f} "
          f"per-song {layer_res['Valence']['per_song_mean_r']:.3f}", flush=True)

json.dump(results, open("mert_layer_probe.json", "w"), indent=2)
print("saved mert_layer_probe.json")
