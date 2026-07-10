# MMAS — Multimodal Music Analysis System

**Dynamic music emotion analysis and song dissection.** Give MMAS any audio
file and it returns the song's *emotion trajectory* — arousal, valence, and
tension over time, with uncertainty — plus a full musical dissection:
structure, key/mode, rhythm, melody, and dynamics, linked together in one
self-contained report.

```
$ mmas analyze song.mp3

  MMAS — song.mp3 (0:45)
  ────────────────────────────────────────────────────
  Arousal   0.83  █████████████░░░
  Valence   0.81  █████████████░░░
  Tension   +0.03
  Quadrant  Happy-Energetic
  Tempo     133.9 BPM · major-leaning (major weight 0.504)
  Sections  S1 0:00, S2 0:37
  Alerts    1
  • Arousal peak at 0:32 coincides with note-density surge, loudness rise.
  Report → mmas_out/song/report.html
```

Unlike static music-emotion tools (one number per song), MMAS predicts emotion
**per half-second**, tracking how a song *moves* — the capability that matters
for music psychology experiments, music-therapy screening, dataset
pre-annotation, and MIR research.

---

## Quick start

```bash
git clone https://github.com/Faraz011/MMAS.git
cd MMAS
pip install -e ".[tool]"        # torch, transformers, librosa, basic-pitch, matplotlib

mmas analyze path/to/song.mp3   # first run downloads MERT-v1-95M (~380 MB) from HF
```

The trained model bundle (`mmas_tool_bundle.pt`, 1 MB) ships inside the package,
so it is present after `pip install` — no separate download. GPU is used
automatically when available; CPU works (a few seconds per song).

### Python / Jupyter

```python
from mmas.tool import analyze

result = analyze("song.mp3")

result.summary              # quadrant, means, tempo, mode, alerts
result.emotions             # DataFrame: time, arousal, valence, tension (+ uncertainty)
result.musical              # measured timelines: note density, key, loudness, ...
result.segments             # heuristic structure with per-section emotion
result.plot_emotions()      # matplotlib figures, inline in notebooks
result.save_report("out/")  # self-contained HTML report + JSON + PNGs
```

### CLI

```bash
mmas analyze song.mp3 -o reports/     # HTML report + terminal summary
mmas analyze *.mp3 --json             # batch, machine-readable
```

---

## What the report contains

Every section is labeled by its epistemic status — the tool never blurs the
line between what the model *estimates* and what is directly *measured*:

| Layer | Status | Content |
|---|---|---|
| Emotion trajectory | **model estimate · validated** | A/V/T curves with 95% uncertainty bands, emotion-space path |
| Musical timelines | **measured** | note density, major/minor weight, key clarity, beat entropy, dissonance, loudness, brightness |
| Transcription | **measured** | Basic Pitch piano roll |
| Structure & alerts | **heuristic** | section segmentation, tension spikes, abrupt transitions |
| Observations | linked evidence | e.g. *"arousal peak at 2:38 coincides with note-density surge"* |

## Validated performance

All numbers are **honest**: songs split before any training, metrics computed
on unseen songs only, reported per dimension. Full protocol, ablations, and
significance tests in [`experiments/FINAL_RESULTS.md`](experiments/FINAL_RESULTS.md).

**DEAM, song-grouped 5-fold CV (1,764 songs, all out-of-fold):**

| | Pooled r | Pooled CCC | Per-song dynamic r |
|---|---|---|---|
| Arousal | 0.819 | 0.818 | 0.363 (59% of songs > 0.35) |
| Valence | 0.681 | 0.675 | 0.206 |

**Joint DEAM+PMEmo model (the one shipped in the tool), unseen test songs:**

| Test set | Arousal r / CCC | Valence r / CCC |
|---|---|---|
| DEAM (356 songs) | 0.797 / 0.795 | 0.662 / 0.649 |
| PMEmo (100 songs) | 0.770 / 0.764 | 0.713 / 0.704 |

The architecture's contribution is *temporal*: against a linear model on
identical features, pooled accuracy is tied but within-song emotion tracking
is ~3× better (paired Wilcoxon over 353 songs, p < 10⁻²⁰, Cohen's d = 0.56).

## How it works

```
audio ──► MERT-v1-95M (frozen, layer 7) ──► Branch A (768-d, 0.5 s grid) ─┐
      └─► Basic Pitch MIDI + chroma ──────► Branch B (10 symbolic) ───────┤
                                                                          ▼
                        32-frame windows ► BranchTCN ×2 ► cross-attention
                                         ► per-frame [arousal, valence, tension]
```

- **Branch A (acoustic):** layer-7 hidden states of MERT-v1-95M — selected by
  probing all 13 layers against dynamic annotations (middle layers win).
- **Branch B (symbolic):** note density, mode ratio, dissonance, beat entropy,
  tempo variance, melodic contour, and Krumhansl–Schmuckler key features —
  derived from automatic transcription, so no score is needed.
- **Training:** MSE + a per-window **(1 − CCC) shape loss**. The shape term
  costs 0.02 pooled correlation and *doubles* within-song tracking
  (0.20 → 0.36 per-song r) — the key design finding.
- **Uncertainty:** std of predictions across overlapping windows.

## Repository layout

```
src/mmas/            the package
  tool/              analysis tool: engine, dissection, result object, HTML report
  features/          acoustic + symbolic feature extractors
  models/            TCN / cross-attention building blocks
  mmas_tool_bundle.pt  trained joint model + preprocessing stats (1 MB, shipped in the wheel)
experiments/         research pipeline, evaluation scripts, results, paper docs
```

## Reproducing the research

Everything behind the numbers — feature extraction, the 5-fold CV ablation
grid, joint training, significance testing — is scripted and indexed in
[`experiments/README.md`](experiments/README.md). Datasets:
[DEAM](https://cvml.unige.ch/databases/DEAM/) and
[PMEmo](https://github.com/HuiZhangDB/PMEmo) (not redistributed here).

## Limitations

- Training data is predominantly **Western popular music**; treat other genres
  and non-Western traditions with caution (the report footer says so too).
- Valence tracking (per-song r ≈ 0.21) is weaker than arousal — a known,
  field-wide gap that we report rather than hide.
- Structure segmentation and alerts are **heuristics**, not validated clinical
  instruments. MMAS is a research tool, not a medical device.
- Transcription quality (Basic Pitch) degrades on dense or heavily percussive
  mixes, which affects the symbolic timelines.

## Citation

A paper describing the system and its evaluation is under review; until then,
please cite this repository:

```bibtex
@software{mmas2026,
  title  = {MMAS: Multimodal Music Analysis System},
  author = {Akhtar, Mohammad Faraz and Parashar, Aditya and Jain, Ayush and
            Gupta, Madhur and Kumar, Ritesh and Chakraborty, Soubhik},
  year   = {2026},
  url    = {https://github.com/Faraz011/MMAS}
}
```

## License

Apache-2.0. Built on [MERT](https://huggingface.co/m-a-p/MERT-v1-95M),
[Basic Pitch](https://github.com/spotify/basic-pitch),
[librosa](https://librosa.org/), and the DEAM and PMEmo datasets — thanks to
their authors.
