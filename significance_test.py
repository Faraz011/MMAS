"""Is the architecture's impact statistically significant?

Paired, per-song comparison on the v4 test split (353 unseen songs):
full DynamicCrossModalTCN (saved predictions) vs Ridge on identical features,
identical split. Wilcoxon signed-rank over per-song dynamic r, plus a
bootstrap CI on the mean difference.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

RUN = Path("pipeline_results/20260401_223042")
SEED, MERT_LAYER = 42, 7

# ---- rebuild the exact v4 data (same code path as dynamic_pipeline.py) ----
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

meta = {"Song_ID", "Frame_Index", "Arousal", "Valence", "Tension", "frametime"}
stats_cols = [c for c in feat_df.columns
              if c not in meta and not c.startswith(("Symbolic_", "MERT_"))]
symb_cols = [c for c in feat_df.columns if c.startswith("Symbolic_")]
sub = feat_df.loc[idx_df.row_idx]

song_arr = {}
for shard in sorted(Path("mert_features").glob("shard_*.npz")):
    with np.load(shard) as zf:
        for k in zf.files:
            song_arr[int(k)] = zf[k][MERT_LAYER]
M = np.zeros((len(idx_df), 768), dtype=np.float32)
ft = idx_df.frametime.values
for sid, g in idx_df.groupby("Song_ID"):
    if sid not in song_arr:
        continue
    arr = song_arr[sid]
    gi = g.index.to_numpy()
    fi = np.clip(np.round(ft[gi] / 0.5).astype(int), 0, len(arr) - 1)
    M[gi] = arr[fi].astype(np.float32)
del song_arr

X = np.hstack([M, sub[stats_cols].values.astype(np.float32),
               sub[symb_cols].values.astype(np.float32)])
songs = idx_df.Song_ID.values

gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_i, test_i = next(gss1.split(X, groups=songs))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_rel, _ = next(gss2.split(X[trval_i], groups=songs[trval_i]))
tr_i = trval_i[tr_rel]

a0, a1 = idx_df.dyn_A.values[tr_i].min(), idx_df.dyn_A.values[tr_i].max()
v0, v1 = idx_df.dyn_V.values[tr_i].min(), idx_df.dyn_V.values[tr_i].max()
yA = (idx_df.dyn_A.values - a0) / (a1 - a0)
yV = (idx_df.dyn_V.values - v0) / (v1 - v0)

mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-8
Xn = (X - mu) / sd

ridge_pred = {}
for name, y in [("Arousal", yA), ("Valence", yV)]:
    m = Ridge(alpha=1.0).fit(Xn[tr_i], y[tr_i])
    ridge_pred[name] = m.predict(Xn[test_i])

ridge_df = pd.DataFrame({"Song_ID": songs[test_i],
                         "gt_Arousal": yA[test_i], "pr_Arousal": ridge_pred["Arousal"],
                         "gt_Valence": yV[test_i], "pr_Valence": ridge_pred["Valence"]})

student_df = pd.read_csv("dynamic_v4_test_predictions.csv")


def per_song_r(df, gt, pr, min_frames=20):
    out = {}
    for sid, g in df.groupby("Song_ID"):
        if len(g) < min_frames or np.std(g[gt].values) < 1e-6:
            continue
        r = pearsonr(g[gt].values, g[pr].values)[0]
        if np.isfinite(r):
            out[sid] = r
    return out


results = {}
for t in ["Arousal", "Valence"]:
    rs_student = per_song_r(student_df, f"GT_{t}", f"Pred_{t}")
    rs_ridge = per_song_r(ridge_df, f"gt_{t}", f"pr_{t}")
    common = sorted(set(rs_student) & set(rs_ridge))
    a = np.array([rs_student[s] for s in common])
    b = np.array([rs_ridge[s] for s in common])
    diff = a - b
    stat, p = wilcoxon(a, b)
    rng = np.random.RandomState(0)
    boots = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    results[t] = {
        "n_songs": len(common),
        "mean_per_song_r_student": round(float(a.mean()), 4),
        "mean_per_song_r_ridge": round(float(b.mean()), 4),
        "mean_difference": round(float(diff.mean()), 4),
        "bootstrap_95CI_difference": [round(float(lo), 4), round(float(hi), 4)],
        "wilcoxon_p": float(f"{p:.3e}"),
        "pct_songs_student_better": round(float((diff > 0).mean() * 100), 1),
        "cohens_d_paired": round(float(diff.mean() / diff.std()), 3),
    }
    print(t, json.dumps(results[t], indent=2))

json.dump(results, open("significance_results.json", "w"), indent=2)
print("saved significance_results.json")
