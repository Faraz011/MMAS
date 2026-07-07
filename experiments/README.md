# MMAS Experiments

Research scripts, results, and paper documentation behind the MMAS publication.
All scripts are run **from the repository root** (paths are root-relative):

```
PYTHONPATH=src python experiments/dynamic_cv.py
```

## Pipeline (in dependency order)

| Stage | Script | Output |
|---|---|---|
| MERT-768 extraction (DEAM) | `extract_mert_full.py` | `mert_features/` (13 layers, 0.5 s grid) |
| MERT-768 extraction (PMEmo) | `extract_mert_pmemo.py` | `mert_features_pmemo/` |
| PMEmo symbolic fix | `extract_pmemo_symbolic.py` | `pmemo_symbolic.csv` (Basic Pitch + chroma) |
| MERT layer selection | `probe_mert_layers.py` | `mert_layer_probe.json` (layer 7 wins) |
| Dynamic model (single split) | `dynamic_pipeline.py` | `dynamic*_results.json` (v1–v4 evolution) |
| **5-fold CV + ablations** | `dynamic_cv.py` | `cv_results/*.json` (7 configs, all OOF) |
| **Joint DEAM+PMEmo** | `dynamic_joint.py` | `joint_*_results.json` |
| Significance testing | `significance_test.py` | `significance_results.json` |

## Forensics (why the original results were invalid)

| Script | Finding |
|---|---|
| `honest_eval_student.py` | original r=0.8903 was in-sample; honest r=0.689 (same config, split before training) |
| `diagnose_performance.py` | PMEmo features broken; MERT-32 subsample weakest group; teachers don't transfer |

## Documents

- `FINAL_RESULTS.md` — paper-ready result tables (5-fold ablations + joint model)
- `PAPER_CORRECTIONS.md` — verified correction list for the manuscript (C1–C25)
- `REVISION_PLAN_ASOC.md` — revision plan for Applied Soft Computing
- `TOOL_AUDIT.md` — computed-vs-surfaced audit that seeded the tool design

Large regenerable artifacts (feature stores, prediction CSVs, dynamic-annotation
extracts) are gitignored; rerun the extraction scripts to rebuild them.
