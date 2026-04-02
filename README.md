# Multimodal Music Analysis System (MMAS)

A comprehensive **multimodal music analysis framework** combining:

- **Two Datasets**: DEAM, PMEmo2019 (with EmoMusic support)
- **Two Feature Branches**: Acoustic (MERT + OpenSMILE) and Symbolic (MIDI-based)
- **Multiple Fusion Strategies**: LDA (linear), TCN + Cross-Attention (neural), variants with ablations
- **Clinical Integration**: Temporal segmentation, safety alerts, learned recommendations
- **Publication-Ready Outputs**: Text and HTML reports with visualizations

---

## 🏗 Project Structure

```
src/mmas/
├── __init__.py                 # Main API exports
├── api.py                      # MMAS class facade
├── ARCHITECTURE.md             # Detailed architecture documentation
│
├── config.py                   # Configuration dataclasses
├── exceptions.py               # Custom exception types
├── models.py                   # Dataclasses (MMASPaths, MMASScope, etc.)
│
├── data/                       # Dataset loading & resolution
│   ├── deam.py                # DEAM (Dynamic Emotion Analysis in Music)
│   ├── pmemo2019.py           # PMEmo2019 dataset
│   └── emomusic.py            # EmoMusic dataset
│
├── features/                   # Feature extraction pipeline
│   ├── acoustic/              # Branch A: Acoustic features
│   │   ├── mert.py            # MERT frozen embeddings (PRIMARY)
│   │   ├── opensmile.py       # Hand-crafted OpenSMILE features (ALTERNATIVE)
│   │   └── mfcc.py            # MFCC delta + vocal presence (ADDITION)
│   │
│   ├── symbolic/              # Branch B: Symbolic features (from MIDI)
│   │   ├── midi.py            # Note density extraction with caching
│   │   ├── harmonic.py        # Mode ratio + dissonance score
│   │   ├── rhythm.py          # Beat entropy + tempo variance
│   │   ├── melodic.py         # Pitch trajectory analysis
│   │   └── chroma.py          # Chroma-based harmonic features
│   │
│   └── preprocessing.py       # Normalization, standardization, splits
│
├── fusion/                     # Multimodal fusion & alignment
│   ├── temporal_alignment.py  # IOT offset, resampling
│   └── feature_fusion.py      # Acoustic + Symbolic fusion orchestration
│
├── models/                     # Machine learning models
│   ├── lda.py                 # Fisher LDA (linear baseline, fully interpretable)
│   ├── teacher.py             # Teacher network for knowledge distillation
│   └── student/               # Neural fusion architectures
│       ├── tcn.py             # TCN blocks + cross-attention + variants
│       └── distillation.py    # Teacher-student KD training
│
├── analysis/                   # Evaluation & validation
│   ├── validation.py          # Baseline comparison (MFCC-SVM)
│   ├── metrics.py             # Pearson r, Spearman ρ, CCC, RMSE
│   ├── ablation.py            # Acoustic vs Symbolic vs Full fusion
│   └── lda_analysis.py        # Feature weight interpretation
│
├── clinical/                   # Clinical analysis & recommendations
│   ├── segmentation.py        # Temporal section detection
│   ├── recommendation.py      # Learned clinical classifier
│   └── alerts.py              # High-tension / abrupt-transition alerts
│
└── reporting/                  # Output formatting
    ├── text_report.py         # Text clinical reports
    ├── html_report.py         # Interactive HTML cards
    └── visualizations.py      # Radar charts, waveform overlays
```

---

## 🔍 Key Features

### Two Audio Emotion Datasets

| Dataset       | Songs | Duration     | Annotations                | Use Case                           |
| ------------- | ----- | ------------ | -------------------------- | ---------------------------------- |
| **DEAM**      | 1,802 | 45 mins each | Per-second Arousal/Valence | Primary training target            |
| **PMEmo2019** | 794   | Variable     | Frame-level A/V            | Cross-validation, teacher training |
| **EmoMusic**  | ~728  | Variable     | Annotations                | Optional auxiliary dataset         |

### Two Feature Branches

#### **Branch A: Acoustic Analysis**

Extracts features directly from audio waveform:

- **MERT Embeddings** (Primary): 24-dim frozen transformer representations + norm + delta
- **OpenSMILE** (Alternative): ~25 hand-crafted spectral/timbral features
- **MFCC Delta**: Rate of timbral change + vocal presence proxy

**Why MERT?** Frozen large-scale music pretraining > handcrafted features, reproducible.

#### **Branch B: Symbolic Analysis**

Analyzes MIDI-reconstructed music structure:

- **Note Density**: Notes-per-second per 0.5s window
- **Harmonic Features**: Major/minor tonality (mode ratio), harmonic tension (dissonance score)
- **Rhythmic Features**: Beat regularity (entropy), tempo stability (BPM variance)
- **Melodic Features**: Pitch trajectory (mean, slope, range) → emotional direction
- **Chroma Harmony**: Tonality weight & key clarity (Krumhansl-Schmuckler profiles)

**Why symbolic?** Music harmony is invisible to acoustic processing alone.

### Multiple Fusion Architectures

#### 1. **LDA (Linear Baseline)**

- Per-target: Arousal, Valence, Tension
- GroupKFold cross-validation (no song leakage)
- Fully interpretable feature weights
- Normalized to 0-100 index
- **Interpretation**: Top-5 discriminative features listed per target

#### 2. **TCN + Cross-Attention (Neural Fusion)**

- Two separate TCN encoders (acoustic & symbolic)
- Acoustic → Symbolic attention (query → key/value)
- Multi-task: simultaneous A/V/T prediction
- Teacher-Student knowledge distillation
- MC Dropout for uncertainty calibration

#### 3. **Ablation Variants** (For Statistical Validation)

- **Without Knowledge Distillation**: Pure cross-attention, no teacher supervisio
- **Acoustic-Only**: Removes symbolic branch (validates necessity)
- **Concatenation Baseline**: Early fusion instead of cross-attention
- **Full MMAS**: All components enabled

### Three Emotion Dimensions

| Dimension   | Features                  | Method               | Interpretation                     |
| ----------- | ------------------------- | -------------------- | ---------------------------------- |
| **Arousal** | 40+ (acoustic + symbolic) | LDA + Neural         | Energy level (0=calm, 100=intense) |
| **Valence** | ~30 (acoustic only)\*     | LDA (symbolic hurts) | Happiness (0=sad, 100=happy)       |
| **Tension** | 40+ (acoustic + symbolic) | LDA + Neural         | Complexity (0=relaxed, 100=tense)  |

\*Note: Harmonic features dominate valence; we use acoustic-only to avoid multicollinearity.

### Clinical Analysis

- **Temporal Segmentation**: Detects Intro/Verse/Chorus/Outro via multimodal novelty
- **Safety Alerts**: High-tension segments, abrupt transitions
- **Clinical Classifier**: Learned model for suitability recommendations
- **Uncertainty Quantification**: MC Dropout confidence intervals on all predictions

---

## 🚀 Installation & Usage

    subgraph "Branch B: Symbolic Analysis"
    Trans --> MIDI[<b>MIDI Event Parsing</b>]
    MIDI --> BERT[<b>Language Modeling</b><br/>MusicBERT]
    MIDI --> GNN[<b>Music Theory Graph</b><br/>Harmonic Entropy/Tension]
    end

    DSP & MERT & BERT & GNN --> Fusion[<b>Module 4: Multimodal Fusion</b><br/>Cross-Attention Network]

    Fusion --> Stat[<b>Module 5: Statistical Core</b><br/>PCA, Regression, Correlation]

    Stat --> Output[<b>Module 6: Report Generation</b><br/>JSON Data + PDF Visuals]

````
## 🧩 Core Modules
### 1. Reconstruction Engine
Objective: High-fidelity Audio-to-Symbolic conversion.

Model: MT3 (Multi-Task Multitrack Music Transformer) or Basic Pitch.

Output: Multi-track MIDI (Type 1) preserving polyphony, velocity, and micro-timing.

### 2. Acoustic Analysis
Objective: Quantify physical and timbral properties.

Deterministic: Spectral Centroid, MFCCs, HPSS (Harmonic-Percussive Separation).

Probabilistic: MERT-v1-330M contextual embeddings for high-level texture representation.

3. Symbolic Analysis
Objective: Analyze composition, syntax, and musical structure.

Language Modeling: MusicBERT with OctupleMIDI encoding for next-note prediction and surprisal.

Graph Theory: Tonal Tension and Harmonic Entropy calculated via Graph Neural Networks (GNN).

4. Multimodal Fusion
Objective: Synthesize heterogeneous data.

Mechanism: Cross-Modal Attention Layer aligning MIDI beats with Audio frames.

Result: A unified feature vector encapsulating both the "sound" and the "score."

5. Multivariate Statistical Core
Objective: Mathematical interpretability and validation.

PCA (Principal Component Analysis): Dimensionality reduction to identify primary musical axes.

Linear Regression: Generates equations ($Y = \beta_0 + \beta_1X_1...$) for predictive modeling.

Correlation Analysis: Pearson/Spearman heatmaps visualizing feature interdependencies.

📊 Reports & Outputs
The system generates a comprehensive Research Report package:

Output Type	Content Description
JSON Data	Raw feature vectors, model coefficients, and probability distributions.
PDF Report	Visual charts, spectral plots, and narrative analysis summaries.
Heatmaps	Correlation matrices showing relationships between acoustic and symbolic features.
Equations	Explicit multivariate linear models for target attributes.
🛠 Technology Stack
Core: Python 3.9+

Deep Learning: PyTorch, Hugging Face Transformers

Audio Processing: Librosa, Torchaudio, Essentia

Symbolic Processing: PrettyMIDI, Music21, MidiTok

Statistics: Scikit-learn, Statsmodels, SciPy

Visualization: Matplotlib, Seaborn

## 💻 Installation & Usage

## 📁 Project Structure

```text
MMAS/
├─ pyproject.toml
├─ src/
│  └─ mmas/
│     ├─ __init__.py
│     ├─ api.py
│     ├─ cli.py
│     ├─ config.py
│     ├─ exceptions.py
│     ├─ models.py
│     ├─ data/
│     │  └─ deam.py
│     ├─ features/
│     │  ├─ targets.py
│     │  └─ symbolic.py
│     └─ pipeline/
│        └─ assembly.py
└─ tests/
  └─ test_api_smoke.py
````

Notebook code has been replaced by installable `.py` modules under `src/mmas`.

### Install as a package

```bash
# Local install from this repository
pip install .

# Editable mode for development
pip install -e .
```

### CLI usage

```bash
mmas check-paths --deam-root deam_data
mmas scope --deam-root deam_data --test-mode --test-count 10
```

After publishing to PyPI, installation will be:

```bash
pip install mmas
```

### Python API quick start

```python
from mmas import MMAS

mmas = MMAS(workspace=".")

# Resolve DEAM paths + load annotation tables
arousal_df, valence_df, paths = mmas.load_deam_annotations("deam_data")

# Build full/test song scope
scope = mmas.build_song_scope(arousal_df, valence_df, test_mode=False)
print(len(scope.selected_songs))

# Standardize any AV dataframe to Arousal/Valence/Tension in [0,1] and [-1,1]
standardized = mmas.standardize_av_tension(arousal_df)
```

### Exposed methods

- `MMAS.resolve_deam_paths(deam_root="deam_data")`
- `MMAS.load_deam_annotations(deam_root="deam_data")`
- `MMAS.build_song_scope(arousal_df, valence_df, test_mode=False, test_count=10)`
- `MMAS.standardize_av_tension(df)`
- `MMAS.get_mert_columns(df)`
  📜 Citation
  If you utilize this architecture in your research, please cite:

text
@misc{MMAS_2026,
title={Multimodal Music Analysis System: A Hybrid Acoustic-Symbolic Framework},
author={[Author Name]},
year={2026},
publisher={GitHub},
journal={Research Architecture v2.0}
}
Developed for research in Computational Musicology and Music Information Retrieval (MIR).
