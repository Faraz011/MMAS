"""MIDI-based features: note density and caching."""

import os
import pickle
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path


MIDI_CACHE_DIR = './mmas_midi_cache'
os.makedirs(MIDI_CACHE_DIR, exist_ok=True)


def _get_basic_pitch_predict():
    """Lazy import basic_pitch.predict with GPU acceleration if available."""
    try:
        from basic_pitch.inference import predict
        # Enable GPU for ONNX runtime if available
        try:
            import onnxruntime as rt
            available_providers = rt.get_available_providers()
            print(f"[MIDI] Available ONNX providers: {available_providers}")
            if 'CUDAExecutionProvider' in available_providers:
                print("[MIDI] CUDA GPU acceleration enabled for basic_pitch")
                # This will be used automatically by basic_pitch if CUDA provider is available
        except Exception:
            pass
        return predict
    except ImportError as e:
        raise ImportError(
            "basic_pitch is required for MIDI extraction. "
            "Install with: pip install 'basic-pitch[onnx]' and 'onnxruntime-gpu'"
        ) from e


def get_midi(audio_file):
    """
    Get MIDI transcription from basic_pitch with disk caching.
    
    Args:
        audio_file: Path to audio file.
        
    Returns:
        pretty_midi.PrettyMIDI object or None.
    """
    predict = _get_basic_pitch_predict()
    
    cache_key = hashlib.md5(audio_file.encode()).hexdigest()
    cache_path = os.path.join(MIDI_CACHE_DIR, f'{cache_key}.pkl')
    
    if os.path.exists(cache_path):
        print(f'Cache hit: {os.path.basename(audio_file)}')
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    
    print(f'Transcribing: {os.path.basename(audio_file)}')
    _, midi_data, _ = predict(audio_file)
    
    with open(cache_path, 'wb') as f:
        pickle.dump(midi_data, f)
    
    total = sum(len(i.notes) for i in midi_data.instruments)
    print(f'Done: {total} notes cached.')
    return midi_data


def extract_note_density(audio_file, step=0.5):
    """
    Compute note density (notes per second) per 0.5s window.
    
    Args:
        audio_file: Path to audio file.
        step: Time step in seconds.
        
    Returns:
        numpy array of note densities.
    """
    midi_data = get_midi(audio_file)
    if midi_data is None:
        return np.array([])
    
    all_notes = []
    for instrument in midi_data.instruments:
        for note in instrument.notes:
            all_notes.append({
                'pitch': note.pitch,
                'start': note.start,
                'end': note.end
            })
    
    if not all_notes:
        return np.array([])
    
    max_time = max(n['end'] for n in all_notes)
    time_steps = np.arange(0, max_time, step)
    density = np.zeros(len(time_steps))
    
    for i, t in enumerate(time_steps):
        window_notes = [n for n in all_notes if n['start'] < t + step and n['end'] > t]
        density[i] = len(window_notes) / step
    
    print(f'Branch B (Note Density): {len(density)} frames')
    return density
