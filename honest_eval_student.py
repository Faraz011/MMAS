"""Honest re-evaluation of the CrossModalTCN student.

Replicates the training configuration of pipeline run 20260401_223042
EXACTLY (same features, same branch split, same architecture, same
hyperparameters, same GroupShuffleSplit(random_state=42) song split),
changing ONE thing: the model is trained only on the TRAIN songs and
evaluated on the held-out VAL songs.

Background: in src/mmas/models/training.py, train_student_with_dual_teachers
trains on the full dataset and only afterwards carves out the "validation"
set for prediction, so the published r=0.8903 was computed on frames the
model had already trained on. This script produces the honest counterpart.

Outputs: honest_eval_results.json + honest_oof_predictions.csv
"""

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
from torch.utils.data import DataLoader, TensorDataset

from mmas.models.student.tcn import TCNCrossAttentionStudent
from mmas.models.training import _temperature_scaled_kl

RUN_DIR = Path("pipeline_results/20260401_223042")
OUT_JSON = Path("honest_eval_results.json")
OUT_PREDS = Path("honest_oof_predictions.csv")

# Original run configuration (from run_full_pipeline.py + training.py defaults)
ALPHA, BETA = 0.15, 0.15
TEMPERATURE = 4.0
EPOCHS = 80
# Original run used batch_size=32; on CPU that takes ~7.5 h, so we use 128
# (same lr, same epochs). Disclosed in the output JSON.
BATCH_SIZE = 128
LR = 3e-4
SEED = 42
TARGETS = ["Arousal", "Valence", "Tension"]


def ccc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mx, my = y_true.mean(), y_pred.mean()
    vx, vy = y_true.var(), y_pred.var()
    cov = np.mean((y_true - mx) * (y_pred - my))
    denom = vx + vy + (mx - my) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def metrics_block(y_true, y_pred):
    return {
        "Pearson_r": float(pearsonr(y_true, y_pred)[0]),
        "Spearman_rho": float(spearmanr(y_true, y_pred)[0]),
        "CCC": ccc(y_true, y_pred),
        "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "n_frames": int(len(y_true)),
    }


def per_song_pearson(df_pred, dim, min_frames=10):
    rs = []
    for _, g in df_pred.groupby(["Domain_ID", "Song_ID"]):
        if len(g) < min_frames:
            continue
        yt, yp = g[f"GT_{dim}"].values, g[f"Pred_{dim}"].values
        if np.std(yt) < 1e-8 or np.std(yp) < 1e-8:
            continue
        rs.append(pearsonr(yt, yp)[0])
    rs = np.asarray(rs)
    return {
        "mean_r": float(np.mean(rs)),
        "median_r": float(np.median(rs)),
        "std_r": float(np.std(rs)),
        "n_songs": int(len(rs)),
    }


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("[1/5] Loading saved artifacts from", RUN_DIR)
    df = pd.read_csv(RUN_DIR / "datasets" / "combined_deam_pmemo_dataset.csv")
    tdf = pd.read_csv(RUN_DIR / "teacher_outputs" / "teacher_outputs_for_student_training.csv")
    assert len(df) == len(tdf) and (df["Song_ID"].values == tdf["Song_ID"].values).all()
    assert np.allclose(df["Arousal"].values, tdf["GT_Arousal"].values, atol=1e-5)

    feat_cols = [c for c in df.columns if c not in ("Song_ID", "Frame_Index", *TARGETS)]
    X = df[feat_cols].values.astype(np.float32)
    y = df[TARGETS].values.astype(np.float32)
    groups = df["Song_ID"].values
    domain_ids = tdf["Domain_ID"].values.astype(np.int64)
    t1 = tdf[["Teacher1_Arousal", "Teacher1_Valence", "Teacher1_Tension"]].values.astype(np.float32)
    t2 = tdf[["Teacher2_Arousal", "Teacher2_Valence", "Teacher2_Tension"]].values.astype(np.float32)

    # Same branch split as the pipeline (n_acoustic = min(61, n_features))
    n_acoustic = min(61, X.shape[1])
    Xa, Xb = X[:, :n_acoustic], X[:, n_acoustic:]
    print(f"    {len(df)} frames, branch A {Xa.shape[1]} cols, branch B {Xb.shape[1]} cols")

    # Identical split to the original evaluation (raw Song_ID groups, rs=42)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, va = next(gss.split(Xa, groups=groups))
    print(f"[2/5] Split: {len(tr)} train frames / {len(va)} val frames "
          f"({len(np.unique(groups[tr]))} vs {len(np.unique(groups[va]))} song-groups)")

    # Normalize with TRAIN statistics only
    def norm(mat):
        mu = mat[tr].mean(axis=0)
        sd = mat[tr].std(axis=0) + 1e-8
        return (mat - mu) / sd

    Xa_n, Xb_n = norm(Xa), norm(Xb)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"    device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    # Pre-materialized tensors + manual batching (DataLoader per-item collate
    # was ~10x slower than the actual compute on this machine)
    A_t = torch.from_numpy(Xa_n[tr]).to(dev)
    B_t = torch.from_numpy(Xb_n[tr]).to(dev)
    Y_t = torch.from_numpy(y[tr]).to(dev)
    D_t = torch.from_numpy(domain_ids[tr]).to(dev)
    T1_t = torch.from_numpy(t1[tr]).to(dev)
    T2_t = torch.from_numpy(t2[tr]).to(dev)
    n_train = len(tr)

    model = TCNCrossAttentionStudent(
        a_dim=Xa.shape[1], b_dim=Xb.shape[1], hidden=64, heads=4, depth=2, dropout=0.2
    ).to(dev)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    mse = nn.MSELoss()

    ckpt = Path("honest_eval_checkpoint.pt")
    start_epoch = 0
    losses = []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False, map_location=dev)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = state["epoch"]
        losses = state["losses"]
        print(f"    resumed from checkpoint at epoch {start_epoch}")

    print(f"[3/5] Training on train songs only ({EPOCHS} epochs, batch {BATCH_SIZE})...")
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        tot, nb = 0.0, 0
        for s in range(0, n_train, BATCH_SIZE):
            idx = perm[s:s + BATCH_SIZE]
            ba, bb, by, bd = A_t[idx], B_t[idx], Y_t[idx], D_t[idx]
            bt1, bt2 = T1_t[idx], T2_t[idx]
            out = model(ba, bb, domain_ids=bd)
            gt_loss = mse(out, by)
            m0, m1 = bd == 0, bd == 1
            kd1 = _temperature_scaled_kl(out[m0], bt1[m0], TEMPERATURE) if m0.any() else torch.tensor(0.0, device=dev)
            kd2 = _temperature_scaled_kl(out[m1], bt2[m1], TEMPERATURE) if m1.any() else torch.tensor(0.0, device=dev)
            loss = (1 - ALPHA - BETA) * gt_loss + ALPHA * kd1 + BETA * kd2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        losses.append(tot / nb)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch + 1, "losses": losses}, ckpt)
        print(f"    epoch {epoch + 1}/{EPOCHS}  loss {losses[-1]:.6f}  ({time.time() - t0:.0f}s)", flush=True)
        # Stop when we reach the original run's final training loss (0.0075,
        # paper Fig. 3): same convergence level, fewer wall-clock hours on CPU.
        if losses[-1] <= 0.0075:
            print(f"    reached original run's final training loss (0.0075) at epoch {epoch + 1}; stopping")
            break

    print("[4/5] Predicting held-out songs...")
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(va), 4096):
            sl = va[s:s + 4096]
            preds.append(model(
                torch.from_numpy(Xa_n[sl]).to(dev), torch.from_numpy(Xb_n[sl]).to(dev),
                domain_ids=torch.from_numpy(domain_ids[sl]).to(dev),
            ).cpu().numpy())
    preds = np.vstack(preds)

    out_df = pd.DataFrame({
        "Song_ID": groups[va], "Domain_ID": domain_ids[va],
        **{f"GT_{d}": y[va][:, i] for i, d in enumerate(TARGETS)},
        **{f"Pred_{d}": preds[:, i] for i, d in enumerate(TARGETS)},
    })
    out_df.to_csv(OUT_PREDS, index=False)

    print("[5/5] Computing metrics...")
    results = {
        "protocol": "Honest: trained on 80% of song-groups only, evaluated on held-out 20% "
                    "(same GroupShuffleSplit rs=42 as original run 20260401_223042)",
        "config": {"alpha": ALPHA, "beta": BETA, "temperature": TEMPERATURE,
                   "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                   "final_train_loss": losses[-1],
                   "epochs_run": len(losses),
                   "deviation_from_original": "batch_size 128 instead of 32 (CPU time); "
                                              "training stopped at the original run's final "
                                              "training loss (0.0075) instead of fixed 80 epochs; "
                                              "all else identical to run 20260401_223042"},
        "pooled": {}, "per_song": {}, "deam_only_pooled": {},
    }
    deam_mask = out_df["Domain_ID"].values == 0
    for i, d in enumerate(TARGETS):
        results["pooled"][d] = metrics_block(y[va][:, i], preds[:, i])
        results["per_song"][d] = per_song_pearson(out_df, d)
        results["deam_only_pooled"][d] = metrics_block(y[va][deam_mask, i], preds[deam_mask, i])
    # Pooled-across-dimensions number comparable to the paper's single headline metric
    results["pooled_arousal_only_headline_equivalent"] = results["pooled"]["Arousal"]

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("pooled", "per_song")}, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {OUT_JSON}, {OUT_PREDS}")


if __name__ == "__main__":
    main()
