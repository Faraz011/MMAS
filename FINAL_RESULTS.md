# MMAS — Final Honest Results (paper-ready tables)

All results: dynamic per-0.5s targets, songs split before training, metrics on
unseen songs only. Produced 2026-07-07. Source JSONs in `cv_results/`,
`joint_deam_pmemo_results.json`, `joint_deam_results.json`.

## Table A — 5-fold CV ablation grid (DEAM, 1,764 songs, all out-of-fold)

Model: windowed CrossModalTCN (win 32 / step 4), MERT-768 layer 7 + 52
acoustic stats (Branch A) x 10 symbolic (Branch B), shape-loss weight 0.5.
Layer 7 selected by linear probe on training songs only (`mert_layer_probe.json`).

| Config | Arousal r / CCC | Arousal per-song r (%>0.35) | Valence r / CCC | Valence per-song r (%>0.35) |
|---|---|---|---|---|
| **Full MMAS** | **0.819 / 0.818** | **0.363 (59.4%)** | **0.681 / 0.675** | **0.206 (44.4%)** |
| − shape loss | 0.843 / 0.840 | 0.204 (42.3%) | 0.705 / 0.689 | 0.089 (32.5%) |
| − cross-attention | 0.797 / 0.790 | 0.382 (60.3%) | 0.672 / 0.652 | 0.214 (43.8%) |
| − symbolic branch | 0.767 / 0.760 | 0.371 (58.6%) | 0.635 / 0.624 | 0.205 (43.2%) |
| symbolic only | 0.367 / 0.323 | 0.123 (40.2%) | 0.274 / 0.216 | 0.042 (31.7%) |
| − MERT-768 (legacy 32-d) | 0.743 / 0.736 | 0.344 (58.7%) | 0.554 / 0.539 | 0.164 (40.9%) |
| Ridge (same features) | 0.829 / 0.823 | 0.126 (27.9%) | 0.691 / 0.668 | 0.048 (19.0%) |

Readings:
- Shape loss: −0.02 pooled, **+0.16/+0.12 per-song** — the temporal-tracking knob.
- Symbolic branch: +0.05 pooled on both dimensions — fusion claim holds.
- MERT-768 vs 32-d subsample: +0.08 arousal / +0.13 valence pooled.
- Cross-attention: +0.02 pooled over concat; per-song equal (state honestly).
- Deep vs Ridge: pooled tied; **~3x per-song tracking** — the architecture's
  contribution is dynamics.
- Official DEAM dynamic baseline (per-song r): arousal 0.36, valence 0.01.
  Full MMAS: 0.363 / 0.206 at 5-fold scale.

## Table B — Joint DEAM+PMEmo (shared self-extracted feature space)

Feature space: MERT-768 L7 + 10 symbolic (both datasets, extracted from raw
audio by this repo; PMEmo Branch B was previously 8/10 dead — fixed).
Split 70/10/20 by song, dataset-prefixed IDs. Test = 356 DEAM + 100 PMEmo songs.

| Test set | Arousal r / CCC | Arousal per-song r | Valence r / CCC | Valence per-song r |
|---|---|---|---|---|
| DEAM (joint model) | 0.797 / 0.795 | 0.331 (58.1%) | 0.662 / 0.649 | 0.225 (46.1%) |
| **PMEmo (joint model)** | **0.770 / 0.764** | 0.253 (50.0%) | **0.713 / 0.704** | 0.287 (50.0%) |
| DEAM-only reference (same space) | 0.810 / 0.799 | 0.310 (54.1%) | 0.661 / 0.649 | 0.212 (46.2%) |

Readings:
- **PMEmo went from broken (arousal r 0.32 / valence 0.16 with the old
  features) to r 0.77 / 0.71** after re-extraction — alignment + Branch B fix.
- PMEmo valence (0.713) exceeds DEAM valence (0.662) — PMEmo's chorus-only
  clips have more consistent valence signal.
- Joint vs DEAM-only: DEAM performance is preserved (slightly better per-song,
  slightly lower pooled) while gaining a second dataset — one model, two
  benchmarks, no domain embedding needed.

## Provenance / reproduction

| Artifact | Produces |
|---|---|
| `extract_mert_full.py`, `extract_mert_pmemo.py` | MERT-768 features (13 layers, 0.5 s grid) |
| `probe_mert_layers.py` | layer selection (train songs only) |
| `extract_pmemo_symbolic.py` | PMEmo Branch B (Basic Pitch + chroma) |
| `dynamic_cv.py` | Table A (5-fold, resumable) |
| `dynamic_joint.py --datasets deam,pmemo` / `--datasets deam` | Table B |
| `dynamic_pipeline.py` | single-split experiments (v1–v4 history) |

Deviations/caveats to state in the paper: tension is a derived target (A−V)
and tracks worst; PMEmo joint results are a single hold-out split (5-fold
pending if reviewers ask); legacy acoustic stats (52) are DEAM-only, so the
joint model uses the portable MERT+symbolic space.
