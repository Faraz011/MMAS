"""Temporal alignment and multimodal fusion."""

import numpy as np
import pandas as pd


IOT_OFFSET_FRAMES = 30  # 15 seconds at 0.5s resolution


def apply_iot_offset(arr, iot_frames=IOT_OFFSET_FRAMES):
    """
    Apply Initial Orientation Time (IOT) offset.
    
    Removes first `iot_frames` frames to account for human cognitive delay.
    """
    if len(arr) <= iot_frames:
        return arr
    return arr[iot_frames:]


def temporal_resample(arr, src_indices, dst_indices):
    """Resample array to different time indices via interpolation."""
    if arr.ndim == 1:
        return np.interp(dst_indices, src_indices, arr)
    else:
        out = np.zeros((len(dst_indices), arr.shape[1]), dtype=arr.dtype)
        for j in range(arr.shape[1]):
            out[:, j] = np.interp(dst_indices, src_indices, arr[:, j])
        return out


def fuse_acoustic_symbolic(
    acoustic_df: pd.DataFrame,
    symbolic_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Fuse acoustic (Branch A) and symbolic (Branch B) DataFrames.
    
    Aligns them to common length and concatenates horizontally.
    
    Args:
        acoustic_df: Acoustic features from Branch A.
        symbolic_df: Symbolic features from Branch B.
        
    Returns:
        Fused DataFrame with all features.
    """
    min_len = min(len(acoustic_df), len(symbolic_df))
    
    # Trim both to common length
    a = acoustic_df.iloc[:min_len].reset_index(drop=True)
    b = symbolic_df.iloc[:min_len].reset_index(drop=True)
    
    # Remove frametime if present
    if 'frametime' in a.columns:
        a = a.drop(columns=['frametime'])
    if 'frametime' in b.columns:
        b = b.drop(columns=['frametime'])
    
    # Concatenate
    fused = pd.concat([a, b], axis=1)
    
    return fused
