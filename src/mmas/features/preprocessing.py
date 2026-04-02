"""Feature preprocessing: normalization and standardization."""

import numpy as np
import pandas as pd
from typing import Tuple


def normalize_01(arr: np.ndarray, value_min: float | None = None, value_max: float | None = None) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    arr = np.asarray(arr, dtype=np.float32)
    mn = float(np.nanmin(arr)) if value_min is None else float(value_min)
    mx = float(np.nanmax(arr)) if value_max is None else float(value_max)
    if float(mx - mn) < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def standardize_av_tension(
    df: pd.DataFrame,
    arousal_min: float | None = None,
    arousal_max: float | None = None,
    valence_min: float | None = None,
    valence_max: float | None = None,
) -> pd.DataFrame:
    """
    Standardize Arousal/Valence/Tension columns.
    
    Maps various column names to standard names and computes Tension,
    as they may vary across datasets (DEAM, PMEmo, EmoMusic).
    """
    out = df.copy()
    
    # Standardize Song_ID
    if 'Song_ID' not in out.columns and 'song_id' in out.columns:
        out['Song_ID'] = out['song_id']
    if 'Song_ID' not in out.columns and 'musicId' in out.columns:
        out['Song_ID'] = out['musicId']
    
    # Standardize Arousal
    if 'Arousal' not in out.columns:
        for c in ['Arousal(mean)', 'Arousal(std)', 'Target_Arousal', 'MMAS_Arousal']:
            if c in out.columns:
                out['Arousal'] = out[c]
                break
    
    # Standardize Valence
    if 'Valence' not in out.columns:
        for c in ['Valence(mean)', 'Valence(std)', 'Target_Valence', 'MMAS_Valence']:
            if c in out.columns:
                out['Valence'] = out[c]
                break
    
    if 'Arousal' not in out.columns or 'Valence' not in out.columns:
        raise ValueError('Could not map Arousal/Valence columns.')
    
    # Normalize and compute Tension
    out['Arousal'] = normalize_01(out['Arousal'].values, arousal_min, arousal_max)
    out['Valence'] = normalize_01(out['Valence'].values, valence_min, valence_max)
    out['Tension'] = np.clip(out['Arousal'] - out['Valence'], -1.0, 1.0)
    
    return out


def song_level_split(
    song_ids: np.ndarray,
    seed=42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split songs into train/val/test at song level (no leakage).
    
    Returns:
        (train_ids, val_ids, test_ids) each as sorted arrays.
    """
    rs = np.random.RandomState(seed)
    uniq = np.unique(song_ids)
    rs.shuffle(uniq)
    n = len(uniq)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    train_ids = uniq[:n_train]
    val_ids = uniq[n_train:n_train + n_val]
    test_ids = uniq[n_train + n_val:]
    return train_ids, val_ids, test_ids
