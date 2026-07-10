"""Package the trained joint model + preprocessing stats into one bundle.

dynamic_joint.py saved only the model weights; inference on new audio also
needs the Branch A/B standardization statistics computed on its training
split. This script re-derives them deterministically (same seed/split) and
writes a single self-contained bundle for the analysis tool.

Output: src/mmas/mmas_tool_bundle.pt (packaged into the wheel)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

SEED, MERT_LAYER = 42, 7
RUN = Path("pipeline_results/20260401_223042")
SYMB = ["Symbolic_NoteD", "Symbolic_Harm_ModRatio", "Symbolic_Diss",
        "Symbolic_BeatEnt", "Symbolic_TempoVar", "Symbolic_PitchMean",
        "Symbolic_Slope", "Symbolic_Range", "Symbolic_MajorW", "Symbolic_KeyClarity"]

t0 = time.time()


def load_mert(dirname):
    arrs = {}
    for shard in sorted(Path(dirname).glob("shard_*.npz")):
        with np.load(shard) as zf:
            for k in zf.files:
                arrs[int(k)] = zf[k][MERT_LAYER]
    return arrs


print("[1/3] Rebuilding joint training frames (same code path as dynamic_joint.py)...")
tables = []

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
            rows.append(f"D_{song_id}")
            feats_m.append(arr[fi].astype(np.float32))
            feats_s.append(r[SYMB].values.astype(np.float32))
tables.append((rows, feats_m, feats_s))
del mert
print(f"    DEAM: {len(rows)} frames")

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
        rows.append(f"P_{mid}")
        feats_m.append(arr[fi].astype(np.float32))
        feats_s.append(symb_map[key])
tables.append((rows, feats_m, feats_s))
del mert
print(f"    PMEmo: {len(rows)} frames")

songs_all = np.concatenate([np.array(t[0]) for t in tables])
Xa = np.vstack([np.array(t[1]) for t in tables])
Xb = np.vstack([np.array(t[2]) for t in tables])

print("[2/3] Recomputing train-split scaler statistics...")
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_i, _ = next(gss1.split(Xa, groups=songs_all))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_rel, _ = next(gss2.split(Xa[trval_i], groups=songs_all[trval_i]))
tr_i = trval_i[tr_rel]

bundle = {
    "model_state": torch.load("joint_deam_pmemo_model.pt", map_location="cpu")["model"],
    "a_mean": Xa[tr_i].mean(0), "a_std": Xa[tr_i].std(0) + 1e-8,
    "b_mean": Xb[tr_i].mean(0), "b_std": Xb[tr_i].std(0) + 1e-8,
    "config": {
        "mert_model": "m-a-p/MERT-v1-95M", "mert_layer": MERT_LAYER,
        "frame_sec": 0.5, "win": 32, "step": 4, "hidden": 64,
        "a_dim": Xa.shape[1], "b_dim": Xb.shape[1],
        "symbolic_cols": SYMB,
        "outputs": ["Arousal", "Valence", "Tension"],
        "output_range": "[0,1] normalized; Tension = Arousal - Valence in [-1,1]",
        "training": "joint DEAM+PMEmo dynamic, shape-loss 0.5, honest song split",
        "eval": "DEAM test: A r=.797 CCC=.795 | PMEmo test: A r=.770, V r=.713",
    },
}
print("[3/3] Saving bundle...")
# Lives inside the package so it is picked up as package-data in the wheel.
out_path = Path(__file__).resolve().parent / "src" / "mmas" / "mmas_tool_bundle.pt"
torch.save(bundle, out_path)
size = out_path.stat().st_size / 1e6
print(f"DONE: {out_path} ({size:.1f} MB) in {(time.time()-t0)/60:.1f} min")
