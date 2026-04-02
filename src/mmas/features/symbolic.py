from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np

from ..exceptions import DependencyNotAvailableError


def _get_basic_pitch_predict():
    try:
        from basic_pitch.inference import predict
    except Exception as exc:
        raise DependencyNotAvailableError(
            "basic_pitch is required for symbolic extraction. Install with: pip install 'mmas[symbolic]'"
        ) from exc
    return predict


def get_midi(audio_file: str | Path, cache_dir: str | Path = "mmas_midi_cache"):
    predict = _get_basic_pitch_predict()

    audio_file = str(audio_file)
    cache_dir_path = Path(cache_dir)
    cache_dir_path.mkdir(parents=True, exist_ok=True)

    cache_key = hashlib.md5(audio_file.encode(), usedforsecurity=False).hexdigest()
    cache_path = cache_dir_path / f"{cache_key}.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)

    _, midi_data, _ = predict(audio_file)

    with cache_path.open("wb") as handle:
        pickle.dump(midi_data, handle)

    return midi_data


def extract_note_density(audio_file: str | Path, step: float = 0.5, cache_dir: str | Path = "mmas_midi_cache") -> np.ndarray:
    midi_data = get_midi(audio_file=audio_file, cache_dir=cache_dir)

    all_notes: list[dict[str, float]] = []
    for instrument in midi_data.instruments:
        for note in instrument.notes:
            all_notes.append({"pitch": note.pitch, "start": note.start, "end": note.end})

    if not all_notes:
        return np.array([])

    max_time = max(note["end"] for note in all_notes)
    time_steps = np.arange(0, max_time, step)
    density = np.zeros(len(time_steps))

    for index, current_time in enumerate(time_steps):
        window_notes = [
            note
            for note in all_notes
            if note["start"] < current_time + step and note["end"] > current_time
        ]
        density[index] = len(window_notes) / step

    return density
