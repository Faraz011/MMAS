"""Why isn't the honest performance higher? Empirical diagnosis.

Uses the saved artifacts of run 20260401_223042 + honest_oof_predictions.csv.
Produces diagnosis_results.json.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

RUN = "pipeline_results/20260401_223042"
TARGETS = ["Arousal", "Valence", "Tension"]


def ccc(a, b):
    mx, my = a.mean(), b.mean()
    cov = np.mean((a - mx) * (b - my))
    d = a.var() + b.var() + (mx - my) ** 2
    return float(2 * cov / d) if d > 0 else 0.0


def block(yt, yp):
    return {"r": round(float(pearsonr(yt, yp)[0]), 4), "CCC": round(ccc(yt, yp), 4),
            "RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4), "n": int(len(yt))}


out = {}

# ---------- 1. Per-domain honest student performance ----------
pred = pd.read_csv("honest_oof_predictions.csv")
out["student_by_domain"] = {}
for dom, name in [(0, "DEAM"), (1, "PMEmo")]:
    sub = pred[pred.Domain_ID == dom]
    song = sub.groupby("Song_ID").mean()
    out["student_by_domain"][name] = {
        t: {"pooled": block(sub[f"GT_{t}"].values, sub[f"Pred_{t}"].values),
            "song_level": block(song[f"GT_{t}"].values, song[f"Pred_{t}"].values)}
        for t in TARGETS
    }

# Regression-to-mean check (song level, combined)
song_all = pred.groupby(["Domain_ID", "Song_ID"]).mean()
out["range_compression"] = {
    t: {"GT_std_across_songs": round(float(song_all[f"GT_{t}"].std()), 4),
        "Pred_std_across_songs": round(float(song_all[f"Pred_{t}"].std()), 4)}
    for t in TARGETS
}

# ---------- 2. Teacher quality on the SAME held-out songs ----------
tdf = pd.read_csv(f"{RUN}/teacher_outputs/teacher_outputs_for_student_training.csv")
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
_, va = next(gss.split(tdf, groups=tdf["Song_ID"].values))
tval = tdf.iloc[va]
out["teachers_on_holdout"] = {}
for tno in (1, 2):
    for dom, name in [(0, "DEAM"), (1, "PMEmo")]:
        sub = tval[tval.Domain_ID == dom]
        out["teachers_on_holdout"][f"Teacher{tno}_on_{name}"] = {
            t: block(sub[f"GT_{t}"].values, sub[f"Teacher{tno}_{t}"].values)["r"]
            for t in TARGETS
        }

# ---------- 3. Song-level linear probes per feature group ----------
df = pd.read_csv(f"{RUN}/datasets/combined_deam_pmemo_dataset.csv")
df["Domain_ID"] = tdf["Domain_ID"].values
feat_cols = [c for c in df.columns if c not in ("Song_ID", "Frame_Index", "Domain_ID", *TARGETS)]
song_df = df.groupby(["Domain_ID", "Song_ID"]).mean().reset_index()

groups_def = {
    "MERT (34)": [c for c in feat_cols if c.startswith("MERT_")],
    "OpenSMILE-acoustic (52)": [c for c in feat_cols if c.startswith("Acoustic_")],
    "Symbolic (10)": [c for c in feat_cols if c.startswith("Symbolic_")],
    "Vocal+frametime (2)": [c for c in feat_cols if c in ("Vocal_Presence", "frametime")],
    "ALL (97)": feat_cols,
    "ALL + Domain_ID": feat_cols + ["Domain_ID"],
}

out["song_level_linear_probe_r"] = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for gname, cols in groups_def.items():
    if not cols:
        continue
    Xg = song_df[cols].values.astype(np.float64)
    Xg = StandardScaler().fit_transform(np.nan_to_num(Xg))
    res = {}
    for t in TARGETS:
        yv = song_df[t].values
        oof = np.zeros(len(yv))
        for tr_i, te_i in kf.split(Xg):
            m = Ridge(alpha=1.0).fit(Xg[tr_i], yv[tr_i])
            oof[te_i] = m.predict(Xg[te_i])
        res[t] = round(float(pearsonr(yv, oof)[0]), 4)
    out["song_level_linear_probe_r"][gname] = res

# ---------- 4. Within-song feature noise vs constant target ----------
# How much do frame predictions vary within a song (pure noise w.r.t. target)?
ws = pred.groupby(["Domain_ID", "Song_ID"]).agg(
    pa=("Pred_Arousal", "std")).pa
out["within_song_pred_std"] = {"mean": round(float(ws.mean()), 4),
                               "note": "GT within-song std is 0; any within-song "
                                       "prediction variance is noise for this task"}

print(json.dumps(out, indent=2))
json.dump(out, open("diagnosis_results.json", "w"), indent=2)
