"""MMAS Complete Documentation and Architecture

## Project Structure

```
src/mmas/
├── __init__.py                          # Package root
├── api.py                               # Main API entry point
│
├── config.py                            # Configuration
├── exceptions.py                        # Custom exceptions
├── models.py                            # Data models
│
├── data/                                # Dataset loading
│   ├── deam.py                          # DEAM dataset
│   ├── pmemo2019.py                     # PMEmo2019 dataset
│   └── emomusic.py                      # EmoMusic dataset
│
├── features/                            # Feature extraction
│   ├── acoustic/                        # Branch A: Acoustic features
│   │   ├── mert.py                      # MERT frozen encoder (primary)
│   │   ├── opensmile.py                 # OpenSMILE handcrafted features
│   │   └── mfcc.py                      # MFCC delta + vocal presence
│   ├── symbolic/                        # Branch B: Symbolic features
│   │   ├── midi.py                      # MIDI transcription + note density
│   │   ├── harmonic.py                  # Mode ratio + dissonance score
│   │   ├── rhythm.py                    # Beat entropy + tempo variance
│   │   ├── melodic.py                   # Pitch trajectory
│   │   └── chroma.py                    # Chroma harmonic features
│   └── preprocessing.py                 # Normalization + splits
│
├── fusion/                              # Multimodal fusion
│   ├── temporal_alignment.py            # IOT offset + resampling
│   └── feature_fusion.py                # Acoustic + symbolic fusion
│
├── models/                              # ML models
│   ├── lda.py                           # Fisher LDA (linear baseline)
│   ├── teacher.py                       # Teacher network
│   └── student/                         # Neural fusion architectures
│       ├── tcn.py                       # TCN blocks + cross-attention
│       └── distillation.py              # Teacher-student training
│
├── analysis/                            # Evaluation & metrics
│   ├── validation.py                    # Validation metrics
│   ├── metrics.py                       # Pearson, Spearman, CCC, RMSE
│   ├── ablation.py                      # Ablation studies
│   └── lda_analysis.py                  # LDA weight analysis
│
├── clinical/                            # Clinical analysis
│   ├── segmentation.py                  # Temporal section detection
│   ├── recommendation.py                # Clinical recommendations
│   └── alerts.py                        # Temporal safety alerts
│
└── reporting/                           # Output formatting
    ├── text_report.py                   # Text reports
    ├── html_report.py                   # HTML reports with visualizations
    └── visualizations.py                # Charts and plots
```

## Two Datasets

1. **DEAM** (Dynamic Emotion in Music):
   - Frame-level arousal/valence
   - Pre-extracted OpenSMILE features
   - ~1000 songs with audio

2. **PMEmo2019**:
   - Alternative annotation source
   - Cross-validation dataset
   - Dynamic continuous annotations

## Two Feature Branches

### Branch A: Acoustic Features

- **Primary**: Frozen MERT embeddings (24 components + norm + delta)
- **Alternative**: OpenSMILE hand-crafted features (25+ spectral/timbral attributes)
- **Addition**: MFCC delta + vocal presence proxy

### Branch B: Symbolic Features (from MIDI)

- **Note Density**: Notes-per-second in 0.5s windows
- **Harmonic**: Mode ratio (major/minor), dissonance score
- **Rhythmic**: Beat entropy, tempo variance
- **Melodic**: Pitch mean, melodic slope, pitch range
- **Chroma**: Major/minor tonality weight, key clarity

## Fusion Architectures

### 1. **LDA (Linear Baseline)**

- Per-target (Arousal/Valence/Tension)
- GroupKFold cross-validation
- 0-100 normalized score
- Fully interpretable weights

### 2. **TCN + Cross-Attention (Neural)**

- Separate TCN encoders for acoustic & symbolic
- Acoustic query -> Symbolic key/value attention
- Multi-task: simultaneous Arousal/Valence/Tension prediction
- Teacher-student knowledge distillation

### 3. **Ablation Variants**

- Without KD (pure cross-attention)
- Acoustic-only (symbolic branch removed)
- Concatenation (no cross-attention)
- Full MMAS (all components)

## Three Target Dimensions

- **Arousal**: Energy level (LDA + full fusion: 40+ features)
- **Valence**: Happiness (LDA + acoustic-only: ~30 features)
- **Tension**: Complexity (LDA + full fusion: 40+ features)

## Clinical Analysis

- **Temporal Segmentation**: Heuristic structure detection (Intro/Verse/Chorus/Outro)
- **Safety Alerts**: High-tension spikes, abrupt transitions
- **Recommendation Model**: Learned classifier for clinical use cases
- **Uncertainty Quantification**: MC Dropout for confidence intervals

## Reporting

- **Text Reports**: Psychological profile + feature summary
- **HTML Cards**: Radar charts, waveform overlays, temporal profiles
- **Validation Metrics**: Pearson r, CCC, RMSE per dataset
- **Ablation Results**: Feature contribution analysis
  """

print(**doc**)
