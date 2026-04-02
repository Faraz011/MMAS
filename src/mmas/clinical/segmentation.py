"""Temporal section segmentation with heuristic boundary detection."""

import numpy as np
import pandas as pd


def segment_song_sections(
    arousal_series=None,
    valence_series=None,
    song_df=None,
    step_seconds=0.5,
    min_section_seconds=6.0,
    max_sections=6,
):
    """
    Detect structural boundaries using multimodal novelty.
    
    Args:
        arousal_series: Arousal values (alternative to song_df)
        valence_series: Valence values (alternative to song_df)
        song_df: DataFrame with song features (alternative to arousal/valence series)
        step_seconds: Frame step size
        min_section_seconds: Minimum section duration
        max_sections: Maximum number of sections
    
    Returns list of section descriptors.
    """
    # Handle both DataFrame and series inputs
    if song_df is None and arousal_series is not None:
        n = len(arousal_series)
        arousal_vals = arousal_series
        valence_vals = valence_series if valence_series is not None else np.zeros(n)
    elif song_df is not None:
        n = len(song_df)
        arousal_vals = song_df['Arousal'].values if 'Arousal' in song_df.columns else np.zeros(n)
        valence_vals = song_df['Valence'].values if 'Valence' in song_df.columns else np.zeros(n)
    else:
        return [{
            'name': 'Full Track',
            'start_idx': 0,
            'end_idx': 1,
            'arousal_mean': 0.5,
            'valence_mean': 0.5,
        }]
    
    if n < 8:
        return [{
            'name': 'Full track',
            'start_idx': 0,
            'end_idx': n,
            'duration_s': n * step_seconds,
            'arousal_mean': np.mean(arousal_vals) if len(arousal_vals) > 0 else 0.5,
            'valence_mean': np.mean(valence_vals) if len(valence_vals) > 0 else 0.5,
            'risk': 'stable' if np.mean(arousal_vals) < 0.7 else 'elevated',
        }]
    
    # Simple heuristic: divide into sections based on arousal shifts
    min_frames = max(2, int(min_section_seconds / step_seconds))
    sections = []
    
    start_idx = 0
    current_arousal_mean = np.mean(arousal_vals[:min_frames])
    
    for i in range(min_frames, n):
        # Calculate local window mean
        window_end = min(i + min_frames, n)
        window_arousal = np.mean(arousal_vals[i:window_end])
        
        # Detect boundary on large arousal shift
        if abs(window_arousal - current_arousal_mean) > 0.3 and i - start_idx >= min_frames:
            sections.append({
                'name': f'Section {len(sections) + 1}',
                'start_idx': start_idx,
                'end_idx': i,
                'duration_s': (i - start_idx) * step_seconds,
                'arousal_mean': np.mean(arousal_vals[start_idx:i]),
                'valence_mean': np.mean(valence_vals[start_idx:i]) if len(valence_vals) > 0 else 0.5,
                'risk': 'elevated' if np.mean(arousal_vals[start_idx:i]) > 0.7 else 'stable',
            })
            start_idx = i
            current_arousal_mean = window_arousal
            
            if len(sections) >= max_sections:
                break
    
    # Add final section
    if start_idx < n:
        sections.append({
            'name': f'Section {len(sections) + 1}',
            'start_idx': start_idx,
            'end_idx': n,
            'duration_s': (n - start_idx) * step_seconds,
            'arousal_mean': np.mean(arousal_vals[start_idx:]),
            'valence_mean': np.mean(valence_vals[start_idx:]) if len(valence_vals) > 0 else 0.5,
            'risk': 'elevated' if np.mean(arousal_vals[start_idx:]) > 0.7 else 'stable',
        })
    
    # If no sections found, return full track
    if not sections:
        return [{
            'name': 'Full track',
            'start_idx': 0,
            'end_idx': n,
            'duration_s': n * step_seconds,
            'arousal_mean': np.mean(arousal_vals),
            'valence_mean': np.mean(valence_vals),
            'risk': 'elevated' if np.mean(arousal_vals) > 0.7 else 'stable',
        }]
    
    return sections


def section_safety_alerts(sections, abrupt_jump_threshold=18.0):
    """Generate alerts for high-tension or abrupt transitions."""
    alerts = []
    # Placeholder  
    return alerts
