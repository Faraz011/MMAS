"""MFCC delta and vocal presence features (Branch A addition)."""

import numpy as np
import pandas as pd
import librosa


def extract_mfcc_features(audio_file, step=0.5, sr=22050):
    """
    Extract MFCC Delta and Vocal Presence proxy per frame.
    
    Args:
        audio_file: Path to audio.
        step: Time step in seconds (0.5).
        sr: Sample rate.
        
    Returns:
        DataFrame with Acoustic_MFCC_Delta and Vocal_Presence columns.
    """
    try:
        y, sr = librosa.load(audio_file, sr=sr)
        hop_length = int(sr * step)
        n_fft = 2048
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
        deltas = librosa.feature.delta(mfccs)
        
        # Mean absolute delta across all 13 coefficients
        mfcc_delta = np.mean(np.abs(deltas), axis=0)
        
        # Vocal-band energy / total energy
        stft_mag = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop_length))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        total_energy = np.sum(stft_mag**2, axis=0) + 1e-10
        vocal_energy = np.sum((stft_mag[vocal_mask, :]**2), axis=0)
        vocal_presence = vocal_energy / total_energy
        
        min_frames = min(len(mfcc_delta), len(vocal_presence))
        mfcc_delta = mfcc_delta[:min_frames]
        vocal_presence = vocal_presence[:min_frames]
        
        out = pd.DataFrame({
            'Acoustic_MFCC_Delta': mfcc_delta,
            'Vocal_Presence': vocal_presence,
        })
        print(f'Branch A (MFCC Delta): shape={out.shape}')
        return out
    
    except Exception as e:
        print(f'ERROR extracting MFCC: {e}')
        return None
