"""Melodic contour features: pitch trajectory and expressiveness."""

import numpy as np
import pandas as pd


def extract_melodic_contour(midi_data, step=0.5):
    """
    Extract Pitch Mean, Melodic Slope, and Pitch Range per window.
    
    Args:
        midi_data: pretty_midi.PrettyMIDI object.
        step: Time step in seconds.
        
    Returns:
        DataFrame with Pitch_Mean, Melodic_Slope, Pitch_Range columns.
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
        return pd.DataFrame(columns=['Pitch_Mean', 'Melodic_Slope', 'Pitch_Range'])
    
    all_notes.sort(key=lambda n: n['start'])
    max_time = max(n['end'] for n in all_notes)
    time_steps = np.arange(0, max_time, step)
    
    pitch_mean = np.zeros(len(time_steps))
    melodic_slope = np.zeros(len(time_steps))
    pitch_range = np.zeros(len(time_steps))
    
    for i, t in enumerate(time_steps):
        wn = [n for n in all_notes if n['start'] < t + step and n['end'] > t]
        if not wn:
            continue
        
        pitches = np.array([n['pitch'] for n in sorted(wn, key=lambda n: n['start'])])
        
        pitch_mean[i] = float(np.mean(pitches))
        
        if len(pitches) >= 2:
            xs = np.arange(len(pitches))
            slope, _ = np.polyfit(xs, pitches, 1)
            melodic_slope[i] = float(slope)
        
        pitch_range[i] = float(np.max(pitches) - np.min(pitches))
    
    out = pd.DataFrame({
        'Symbolic_PitchMean': pitch_mean,
        'Symbolic_Slope': melodic_slope,
        'Symbolic_Range': pitch_range
    })
    print(f'Branch B (Melodic): shape={out.shape}')
    return out
