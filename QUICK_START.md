# MMAS Full Pipeline - Setup & Patching Guide

## 🚀 QUICK START (5 minutes)

### 1. Install Dependencies

```bash
cd c:\Users\Faraz\MMAS
python -m venv venv
venv\Scripts\activate

# Core dependencies
pip install numpy pandas scikit-learn librosa scipy transformers torch

# Audio processing (optional, but needed for full pipeline)
pip install "basic-pitch[onnx]"  # For MIDI transcription
pip install opensmile-python     # For hand-crafted features
```

### 2. Run Full Pipeline

```bash
python run_full_pipeline.py
```

This executes all 13 steps:

- ✓ Load datasets (DEAM, PMEmo2019)
- ✓ Extract acoustic features (MERT, OpenSMILE, MFCC)
- ✓ Extract symbolic features (MIDI, harmonic, rhythm, melodic, chroma)
- ✓ Temporal alignment & fusion
- ✓ LDA baseline training
- ✓ Teacher network training
- ✓ Student with Knowledge Distillation
- ✓ Evaluation & metrics
- ✓ Ablation study
- ✓ Clinical analysis & segmentation
- ✓ Report generation

---

## 🔧 PATCHING STATUS

### ✓ COMPLETE (No issues found)

- [x] Core MMAS package structure
- [x] Data loading modules (DEAM, PMEmo2019, EmoMusic)
- [x] Acoustic feature extraction (MERT, OpenSMILE, MFCC)
- [x] Symbolic feature extraction (MIDI, harmonic, rhythm, melodic, chroma)
- [x] Fusion & temporal alignment
- [x] LDA baseline model
- [x] Teacher network & training
- [x] Student TCN + Cross-Attention
- [x] Knowledge distillation training
- [x] Metrics (Pearson, CCC, RMSE, Spearman)
- [x] Ablation study framework
- [x] LDA analysis
- [x] Clinical segmentation
- [x] Report generation (text & HTML)
- [x] Visualizations (radar, waveform, plots)

### ✓ MINOR NOTE (Harmless)

- File: `src/mmas/features/symbolic/` (package directory exists)
- Status: Not used (imports come from `src/mmas/features/symbolic.py`)
- Action: Can keep as-is (provides reference implementations)

---

## 📁 ARCHITECTURE VERIFIED

```
src/mmas/
├── __init__.py                    ✓ Exports: MMAS, MMASConfig, etc.
├── api.py                         ✓ Main MMAS class
├── cli.py                         ✓ CLI entry point
├── config.py                      ✓ Configuration
├── models.py                      ✓ Data models
├── exceptions.py                  ✓ Custom exceptions
│
├── data/                          ✓ Dataset loading
│   ├── deam.py                   ✓ DEAM with path resolution
│   ├── pmemo2019.py              ✓ PMEmo2019 frame-level
│   └── emomusic.py               ✓ EmoMusic optional
│
├── features/                      ✓ Feature extraction
│   ├── preprocessing.py           ✓ Normalization, splits
│   ├── symbolic.py                ✓ MIDI features (PRIMARY)
│   ├── targets.py                 ✓ Target standardization
│   ├── acoustic/                  ✓ Acoustic features
│   │   ├── mert.py               ✓ Frozen embeddings
│   │   ├── opensmile.py          ✓ Hand-crafted features
│   │   └── mfcc.py               ✓ MFCC delta
│   └── symbolic/                  ℹ Reference impl (not imported)
│
├── fusion/                        ✓ Alignment & fusion
│   ├── temporal_alignment.py      ✓ IOT offset, resampling
│   └── feature_fusion.py          ✓ Orchestration
│
├── models/                        ✓ ML models
│   ├── lda.py                    ✓ GroupKFold LDA
│   ├── teacher.py                ✓ Teacher MLP
│   └── student/
│       ├── tcn.py                ✓ TCN + Cross-Attention
│       └── distillation.py       ✓ Knowledge distillation
│
├── analysis/                      ✓ Evaluation
│   ├── validation.py              ✓ Baseline SVM
│   ├── metrics.py                 ✓ Pearson, CCC, RMSE
│   ├── ablation.py                ✓ Branch contribution
│   └── lda_analysis.py            ✓ Feature weights
│
├── clinical/                      ✓ Clinical analysis
│   ├── segmentation.py            ✓ Section detection
│   ├── recommendation.py          ✓ Clinical classifier
│   └── alerts.py                  ✓ Safety alerts
│
└── reporting/                     ✓ Results presentation
    ├── text_report.py             ✓ Clinical narratives
    ├── html_report.py             ✓ Interactive cards
    └── visualizations.py          ✓ Radar, waveforms, plots
```

---

## 🔍 HOW TO USE THE PIPELINE

### Option A: Run Full Pipeline at Once

```bash
python run_full_pipeline.py
```

Handles synthetic data if real datasets aren't available. ~2-3 minutes, goes through all 13 steps.

### Option B: Use MMAS API Directly

```python
from mmas import MMAS
import pandas as pd

# Initialize
mmas = MMAS(workspace=".")

# Load DEAM
arousal_df, valence_df, paths = mmas.load_deam_annotations(deam_root="deam_data")

# Extract acoustic features
from mmas.features.acoustic import load_acoustic_mert
mert_df = load_acoustic_mert(audio_file="song.mp3")

# Extract symbolic features
from mmas.features.symbolic import extract_note_density, extract_harmonic_features
note_density = extract_note_density("song.mp3")
harmonic = extract_harmonic_features(midi_data)

# Fuse
from mmas.fusion.temporal_alignment import fuse_acoustic_symbolic
fused = fuse_acoustic_symbolic(acoustic_df, symbolic_df)

# Train models
from mmas.models.lda import fit_lda_per_target
lda_result = fit_lda_per_target(X, y_continuous, groups)

from mmas.models.teacher import train_teacher_on_dataset
teacher = train_teacher_on_dataset(X, y_av, groups)

from mmas.models.student.distillation import train_student_with_kd
student = train_student_with_kd(branch_a, branch_b, windows, teacher_model)

# Evaluate
from mmas.analysis.metrics import pearsonr_safe, ccc, rmse
r = pearsonr_safe(y_true, y_pred)
cc = ccc(y_true, y_pred)
error = rmse(y_true, y_pred)

# Clinical analysis
from mmas.clinical.segmentation import segment_song_sections
sections = segment_song_sections(arousal_series, valence_series)

# Generate reports
from mmas.reporting.text_report import generate_audio_report
report = generate_audio_report(song_id, arousal, valence, tension)

from mmas.reporting.visualizations import plot_index_vs_groundtruth
plot_index_vs_groundtruth(y_true, y_pred)
```

### Option C: Command Line Interface

```bash
# View available commands
python -m mmas --help

# Load and process dataset
python -m mmas load deam_data

# Train models
python -m mmas train --model lda --output results/
python -m mmas train --model teacher --epochs 50
python -m mmas train --model student --kd

# Evaluate
python -m mmas evaluate --ground-truth annotations/ --predictions results/
```

---

## 📊 WHAT EACH STEP DOES

### Step 1: Load Datasets

- Loads DEAM continuous emotion annotations (Arousal + Valence)
- Supports PMEmo2019 and EmoMusic as alternatives
- Handles variable directory structures with dynamic path resolution

### Step 2: Build Song Scope

- Finds overlapping songs between Arousal/Valence annotations
- Creates train/val/test split **at song level** (prevents leakage)
- Returns MMASScope with selected songs

### Step 3-4: Extract Acoustic & Symbolic Features

- **Branch A (Acoustic)**:
  - MERT: Frozen 24-dim embeddings from pre-trained m-a-p/MERT-v1-95M
  - OpenSMILE: 25+ hand-crafted spectral/prosodic features
  - MFCC: Delta (rate of change) + vocal presence ratio
  - Total: ~56 features

- **Branch B (Symbolic)** from MIDI (via basic_pitch):
  - Note density: Notes per second
  - Harmonic: Mode ratio (major scale), dissonance score
  - Rhythm: Beat entropy, tempo variance
  - Melodic: Pitch mean, slope (trajectory), range
  - Chroma: Tonality (Krumhansl-Schmuckler correlation)
  - Total: ~10 features

### Step 5: Temporal Alignment & Fusion

- Applies IOT (Initial Orientation Time) offset (30 frames = 15s)
  - Accounts for human cognitive delay in continuous annotation
- Resamples to common 0.5s grid via linear interpolation
- Concatenates: [Branch A features] + [Branch B features]
- Total: ~66 features

### Step 6: Build Target Table

- Extracts Arousal/Valence from annotations
- Computes Tension = Arousal - Valence
- Standardizes all to [0, 1] range
- Creates frame-level supervision labels

### Step 7: LDA Baseline

- Trains Linear Discriminant Analysis per target
- Uses GroupKFold (5 folds by song)
- Maps continuous to binary classification
- Outputs: Out-of-fold scores normalized to 0-100

### Step 8: Teacher Network

- 3-layer MLP: 66 → 128 → 128 → 2 (Arousal, Valence)
- Trained on single dataset, validated on held-out songs
- Predicts normalized emotion indices

### Step 9: Student with Knowledge Distillation

- **Architecture**:
  - Branch A TCN: [Acoustic features] → temporal modeling
  - Branch B TCN: [Symbolic features] → temporal modeling
  - Cross-Attention: Acoustic queries symbolic features
  - Fusion: Concatenate all → 3-output head (A, V, T)
- **Training**:
  - Mixed loss: (1-α)×MSE_hard + α×KL_soft
  - Temperature scaling: 2.0
  - KL weight α: 0.35
  - 35 epochs, 16-frame windows, stride 1
  - Early stopping on validation

### Step 10-11: Evaluation & Ablation

- **Metrics**: Pearson r, Spearman ρ, CCC (concordance), RMSE
- **Ablation**: Compares acoustic-only, symbolic-only, fusion via LDA
- Validates that each branch contributes meaningfully

### Step 12: Clinical Analysis

- Segments song into sections (Intro, Verse, Chorus, Outro, Bridge, Solo)
- Uses multimodal novelty heuristic for boundaries
- Computes arousal/tension statistics per section
- Flags high-risk segments (tension > 0.7)
- Detects abrupt transitions (Δtension > 0.3 per frame)

### Step 13: Reporting

- **Text Reports**: Narrative summaries with feature interpretation
- **HTML Cards**: Interactive cards with temporal tables, risk color-coding
- **Visualizations**:
  - 6-axis radar chart (arousal, tension, complexity, brightness, rhythmic stability, harmonic consonance)
  - Time-series plot (predictions vs ground truth)
  - Waveform overlay with temporal risk color coding
  - LDA feature weight bar plots

---

## ⚙️ CONFIGURATION

All configurable via `src/mmas/config.py`:

```python
from mmas.config import MMASConfig

config = MMASConfig(
    # Data
    deam_root="deam_data",

    # Features
    mert_model_name="m-a-p/MERT-v1-95M",
    midi_cache_dir="mmas_midi_cache",

    # Preprocessing
    iot_offset_frames=30,  # 15s @ 0.5s
    normalize_targets=True,

    # Models
    lda_n_splits=5,
    teacher_hidden_dim=128,
    teacher_epochs=50,
    student_tcn_blocks=3,
    student_tcn_dilations=[1, 2, 4],
    student_kd_alpha=0.35,
    student_kd_temperature=2.0,

    # Clinical
    min_section_seconds=6.0,
    max_sections=6,

    # Device
    device="cuda" if torch.cuda.is_available() else "cpu"
)
```

---

## 🐛 TROUBLESHOOTING

### Error: `basic_pitch not installed`

```bash
pip install "basic-pitch[onnx]"
```

### Error: `transformers/torch not found`

```bash
pip install torch transformers
```

### Error: `DEAM dataset not found`

- Pipeline auto-generates synthetic data for demo
- Place DEAM at `./deam_data/` or set `deam_root` parameter

### Error: Memory issues with MERT

- MERT model is ~380MB
- Move to CPU: `device='cpu'` in config
- Or reduce batch size in feature extraction

### Error: MIDI transcription slow

- First run: basic_pitch processes audio (~seconds per song)
- Subsequent runs: Instant (disk cache in `./mmas_midi_cache/`)

---

## ✨ NEXT STEPS

1. **Load your datasets**:
   - DEAM: `load_deam_annotations()`
   - PMEmo2019: `load_pmemo2019_annotations()`
   - Custom: Follow same structure (song_id, frame-level targets)

2. **Adjust hyperparameters**:
   - Teacher: epochs, hidden_dim, learning_rate
   - Student: blocks, dilations, KD alpha, temperature
   - Evaluation: n_splits, metrics

3. **Deploy clinical system**:
   - Use segmentation + recommendations
   - Integrate alerts into music therapy app
   - Fine-tune on clinical labels

4. **Contribute**:
   - Add new feature extractors
   - Improve neural architectures
   - Benchmark against baselines

---

**You're all set! Run `python run_full_pipeline.py` to see everything in action.** 🎵
