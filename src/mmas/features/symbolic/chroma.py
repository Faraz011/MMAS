"""Chroma-based harmonic features from audio signal."""

import numpy as np
import pandas as pd
import librosa


def extract_chroma_features(audio_file, step=0.5, sr=22050):
    """
    Extract Harmonic_MajorWeight and Harmonic_KeyClarity from chroma features.
    
    Uses Krumhansl-Schmuckler key profiles to assess major/minor tonality.
    
    Args:
        audio_file: Path to audio file.
        step: Time step in seconds.
        sr: Sample rate.
        
    Returns:
        DataFrame with harmonic features.
    """
    try:
        y, sr = librosa.load(audio_file, sr=sr)
        hop_length = int(sr * step)
        
        # Chroma Energy Normalized Statistics
        chroma = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=hop_length)
        
        # Krumhansl-Schmuckler key profiles
        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                                  2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                                  2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        
        major_weight = np.zeros(chroma.shape[1])
        key_clarity = np.zeros(chroma.shape[1])
        
        for i in range(chroma.shape[1]):
            frame = chroma[:, i]
            if frame.sum() < 1e-6:
                continue
            
            major_corr = max(
                np.corrcoef(frame, np.roll(major_profile, k))[0, 1]
                for k in range(12)
            )
            minor_corr = max(
                np.corrcoef(frame, np.roll(minor_profile, k))[0, 1]
                for k in range(12)
            )
            
            denom = major_corr + minor_corr + 1e-8
            major_weight[i] = major_corr / denom
            key_clarity[i] = max(major_corr, minor_corr)
        
        out = pd.DataFrame({
            'Symbolic_MajorW': major_weight,
            'Symbolic_KeyClarity': key_clarity,
        })
        print(f'Branch B (Chroma): shape={out.shape}')
        return out
    
    except Exception as e:
        print(f'ERROR in chroma features: {e}')
        return pd.DataFrame({
            'Symbolic_MajorW': np.zeros(1),
            'Symbolic_KeyClarity': np.zeros(1),
        })
