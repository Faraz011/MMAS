# MMAS Tool Audit — what is computed vs. what is surfaced

Purpose: support an accurate "Software" section in the paper and a roadmap for
the "full song dissection" product vision. Verified against `src/mmas/` and
sample outputs in `pipeline_results/20260403_132145/`.

## 1. Computed internally AND surfaced to users

| Capability | Where computed | Where surfaced |
|---|---|---|
| A/V/T time-series statistics | pipeline | text + markdown reports, timeseries plots |
| Emotion-quadrant classification | `research_report.py` | research report ("Sad-Calm" etc.) |
| Ablation comparison | `analysis/ablation.py` | `ablation_comparison.png`, JSON |
| LDA-vs-TCN diagnostics | `reporting/visualizations.py` | 4-panel diagnostic plot |
| Feature correlation / activation heatmaps | pipeline | plots |
| Training diagnostics | pipeline | `training_diagnostics.json`, loss plots |

## 2. Computed internally but NOT surfaced (cheap wins for the "dissection" vision)

| Capability | Where it lives | Note |
|---|---|---|
| Key clarity + major/minor weight per frame | `features/symbolic/chroma.py` | Krumhansl–Schmuckler — a key/mode timeline is nearly free |
| Beat entropy + tempo variance per frame | `features/symbolic/rhythm.py` | rhythmic-stability timeline |
| Melodic contour (mean/slope/range) | `features/symbolic/melodic.py` | melody-shape summary |
| Note density (MIDI) | `features/symbolic/midi.py` | already cached per song |
| Vocal presence proxy | `features/acoustic/mert.py` | vocal/instrumental timeline |
| Temporal segmentation into sections | `clinical/segmentation.py` | heuristic; only used in clinical report path |
| High-tension / abrupt-transition alerts | `clinical/alerts.py` | rule-based, thresholds 70/18 |
| Radar chart, waveform overlay | `reporting/visualizations.py` | helpers exist (`build_radar_chart_base64`, partly stubbed) |

## 3. Claimed or implied but NOT implemented

| Claim | Reality |
|---|---|
| `MMAS().analyze()` "loads pre-trained weights" (paper §Software) | **No model is loaded.** `api.py:analyze()` returns heuristics: arousal = 0.7·norm(MERT-norm) + 0.3·norm(note-density); valence = norm(MERT_Emb_01); tension = |∇arousal|. |
| MC Dropout 95% CIs (paper §Uncertainty) | Not implemented anywhere in `src/`. |
| Learned clinical recommendations | `clinical/recommendation.py` is a stub (`train_clinical_classifier: pass`; `predict_clinical_labels` returns a hardcoded dict). |
| HTML "interactive report cards" | `html_report.py:render_report_card` exists but is minimal; not wired into the main pipeline output. |

## 4. Path to the "input a song → full dissection" product

Priority order (highest value / lowest effort first):

1. **Wire the trained student into `analyze()`** — load `student_model.pt`,
   run the real feature pipeline (MERT + OpenSMILE-equivalents + Basic Pitch
   symbolic), emit per-frame A/V/T. Decide the domain-ID policy for unseen
   audio (neutral embedding or averaging both domains). Without this, the
   released package contradicts the paper.
2. **Surface the symbolic timelines** already computed (key/mode, beat
   entropy, note density, vocal presence) as first-class report sections —
   this is the human-readable "dissection" content, and it's nearly free.
3. **Promote segmentation** from the clinical path to the general report
   (section boundaries + per-section emotion summary).
4. Implement or remove: MC-dropout CIs, clinical classifier, HTML cards.
5. Package hygiene: `pyproject.toml` deps list only numpy/pandas — torch,
   librosa, transformers (MERT), opensmile, scipy, scikit-learn, matplotlib
   are all needed at runtime but undeclared.
