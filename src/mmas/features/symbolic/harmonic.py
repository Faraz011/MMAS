"""Harmonic features: mode ratio and dissonance score."""

import numpy as np
import pandas as pd


# Major scale pitch classes
MAJOR_PC = {0, 2, 4, 5, 7, 9, 11}
# Dissonant intervals (semitones)
DISSONANT = {1, 2}


def extract_harmonic_features(midi_data, step=0.5):
    """
    Extract Mode Ratio and Dissonance Score per window.
    
    Args:
        midi_data: pretty_midi.PrettyMIDI object.
        step: Time step in seconds.
        
    Returns:
        DataFrame with Mode_Ratio and Dissonance_Score columns.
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
        return pd.DataFrame(columns=['Mode_Ratio', 'Dissonance_Score'])
    
    max_time = max(n['end'] for n in all_notes)
    time_steps = np.arange(0, max_time, step)
    
    mode_ratio = np.zeros(len(time_steps))
    dissonance_score = np.zeros(len(time_steps))
    
    for i, t in enumerate(time_steps):
        wn = [n for n in all_notes if n['start'] < t + step and n['end'] > t]
        if not wn:
            continue
        
        pitches = [n['pitch'] for n in wn]
        pcs = [p % 12 for p in pitches]
        
        # Mode ratio: fraction in major pitch class
        mode_ratio[i] = sum(1 for pc in pcs if pc in MAJOR_PC) / len(pcs)
        
        # Dissonance score: ratio of clashing note pairs
        if len(pitches) >= 2:
            pairs = [(pitches[a], pitches[b])
                    for a in range(len(pitches))
                    for b in range(a+1, len(pitches))]
            dissonant_pairs = sum(1 for a, b in pairs if abs(a - b) % 12 in DISSONANT)
            dissonance_score[i] = dissonant_pairs / len(pairs)
    
    out = pd.DataFrame({
        'Symbolic_Harm_ModRatio': mode_ratio,
        'Symbolic_Diss': dissonance_score
    })
    print(f'Branch B (Harmonic): shape={out.shape}')
    return out
