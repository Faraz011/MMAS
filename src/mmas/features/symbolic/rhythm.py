"""Rhythmic features: beat entropy and tempo variance."""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy


def extract_rhythm_features(midi_data, step=0.5, window_size=4.0):
    """
    Extract Beat Entropy and Tempo Variance per window.
    
    Args:
        midi_data: pretty_midi.PrettyMIDI object.
        step: Time step in seconds.
        window_size: Context window for beat analysis.
        
    Returns:
        DataFrame with Beat_Entropy and Tempo_Variance columns.
    """
    all_notes = []
    for instrument in midi_data.instruments:
        for note in instrument.notes:
            all_notes.append({
                'pitch': note.pitch,
                'start': note.start,
                'end': note.end
            })
    
    if not all_notes:
        return pd.DataFrame(columns=['Beat_Entropy', 'Tempo_Variance'])
    
    onsets = sorted(set(round(n['start'], 3) for n in all_notes))
    max_time = max(n['end'] for n in all_notes)
    time_steps = np.arange(0, max_time, step)
    
    beat_entropy = np.zeros(len(time_steps))
    tempo_variance = np.zeros(len(time_steps))
    
    for i, t in enumerate(time_steps):
        ctx_onsets = [o for o in onsets if t <= o < t + window_size]
        if len(ctx_onsets) < 3:
            continue
        
        iois = np.diff(ctx_onsets)
        iois = iois[iois > 0.01]
        if len(iois) == 0:
            continue
        
        # Beat entropy
        hist, _ = np.histogram(iois, bins=10)
        hist = hist[hist > 0]
        probs = hist / hist.sum()
        beat_entropy[i] = float(scipy_entropy(probs))
        
        # Tempo variance
        bpms = 60.0 / iois
        tempo_variance[i] = float(np.std(bpms))
    
    out = pd.DataFrame({
        'Symbolic_BeatEnt': beat_entropy,
        'Symbolic_TempoVar': tempo_variance
    })
    print(f'Branch B (Rhythm): shape={out.shape}')
    return out
