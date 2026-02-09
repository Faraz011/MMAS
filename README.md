# Multimodal Music Analysis System (MMAS)

[![Research Grade](https://img.shields.io/badge/Research-Standard-blue.svg)](#)
[![Architecture](https://img.shields.io/badge/Architecture-Hybrid%20Acoustic%2Bsymbolic-green.svg)](#)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)](#)
[![License](https://img.shields.io/badge/License-Apache2.0-yellow.svg)](LICENSE)

A research-grade, hybrid architecture for **acoustic + symbolic** music analysis, integrating deep learning with multivariate statistical modeling.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Core Modules](#core-modules)
  - [1. Reconstruction Engine](#1-reconstruction-engine)
  - [2. Acoustic Analysis](#2-acoustic-analysis)
  - [3. Symbolic Analysis](#3-symbolic-analysis)
  - [4. Multimodal Fusion](#4-multimodal-fusion)
  - [5. Multivariate Statistical Core](#5-multivariate-statistical-core)
- [Reports & Outputs](#reports--outputs)
- [Technology Stack](#technology-stack)
- [Installation & Usage](#installation--usage)
- [Citation](#citation)

---

## 🔍 Project Overview

The **Multimodal Music Analysis System (MMAS)** is a modular, high-performance framework designed to bridge the "Semantic Gap" in Music Information Retrieval (MIR). Unlike traditional systems that rely solely on audio *or* symbolic data, MMAS processes both simultaneously.

**Key Capabilities:**
- **Dual-Path Processing:** Analyzes raw audio waveforms and reconstructed symbolic notation in parallel.
- **Explainable AI:** Uses multivariate statistics to transform "black-box" neural embeddings into interpretative mathematical models.
- **Research-Ready:** Outputs publication-grade data including correlation matrices, PCA loading plots, and statistically validated regression models.

---

## 🏗 System Architecture

The system implements a **Y-Architecture** (Late Fusion Topology), ensuring robustness against noise in either domain.

```mermaid
graph TD
    Input[<b>Input: Audio File</b><br/>.wav / .mp3 / .mp4] --> Trans[<b>Module 1: Reconstruction</b><br/>Audio-to-MIDI Transcription]
    
    subgraph "Branch A: Acoustic Analysis"
    Trans --> DSP[<b>Signal Processing</b><br/>Librosa / Spectral Features]
    Trans --> MERT[<b>Deep Embeddings</b><br/>MERT Transformer]
    end
    
    subgraph "Branch B: Symbolic Analysis"
    Trans --> MIDI[<b>MIDI Event Parsing</b>]
    MIDI --> BERT[<b>Language Modeling</b><br/>MusicBERT]
    MIDI --> GNN[<b>Music Theory Graph</b><br/>Harmonic Entropy/Tension]
    end
    
    DSP & MERT & BERT & GNN --> Fusion[<b>Module 4: Multimodal Fusion</b><br/>Cross-Attention Network]
    
    Fusion --> Stat[<b>Module 5: Statistical Core</b><br/>PCA, Regression, Correlation]
    
    Stat --> Output[<b>Module 6: Report Generation</b><br/>JSON Data + PDF Visuals]
```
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

💻 Installation & Usage
bash
# Clone the repository
git clone https://github.com/yourusername/MMAS.git

# Install dependencies
pip install -r requirements.txt

# Run analysis on a file
python main.py --input "data/sample_audio.wav" --mode research --output_format pdf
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


