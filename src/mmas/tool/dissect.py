"""Descriptive song-dissection layers (measurements, not predictions).

Everything here is computed directly from the signal or the MIDI
transcription by established algorithms — no accuracy claims attached,
unlike the validated emotion engine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FRAME_SEC = 0.5


def dissect_audio(wav: np.ndarray, sr: int, symbolic_series: dict, times: np.ndarray) -> pd.DataFrame:
    """Per-0.5s musical/acoustic timelines aligned with the emotion grid."""
    import librosa

    n = len(times)
    hop = int(sr * FRAME_SEC)

    rms = librosa.feature.rms(y=wav, frame_length=hop * 2, hop_length=hop)[0][:n]
    loudness_db = 20 * np.log10(np.maximum(rms, 1e-6))
    centroid = librosa.feature.spectral_centroid(y=wav, sr=sr, hop_length=hop)[0][:n]

    def pad(x):
        out = np.full(n, np.nan, dtype=np.float32)
        out[:min(len(x), n)] = x[:n]
        return out

    df = pd.DataFrame({
        "time": times,
        "loudness_db": pad(loudness_db),
        "brightness_hz": pad(centroid),
        "note_density": pad(symbolic_series["Symbolic_NoteD"]),
        "major_weight": pad(symbolic_series["Symbolic_MajorW"]),
        "key_clarity": pad(symbolic_series["Symbolic_KeyClarity"]),
        "beat_entropy": pad(symbolic_series["Symbolic_BeatEnt"]),
        "dissonance": pad(symbolic_series["Symbolic_Diss"]),
        "pitch_mean": pad(symbolic_series["Symbolic_PitchMean"]),
    })
    return df


def global_descriptors(wav: np.ndarray, sr: int, musical: pd.DataFrame) -> dict:
    """Song-level measurements for the summary block."""
    import librosa

    tempo, _ = librosa.beat.beat_track(y=wav, sr=sr)
    mw = musical["major_weight"].mean()
    return {
        "duration_s": round(len(wav) / sr, 1),
        "tempo_bpm": round(float(np.atleast_1d(tempo)[0]), 1),
        "mode": "major-leaning" if mw >= 0.5 else "minor-leaning",
        "major_weight": round(float(mw), 3),
        "key_clarity": round(float(musical["key_clarity"].mean()), 3),
        "mean_loudness_db": round(float(musical["loudness_db"].mean()), 1),
        "note_density_per_s": round(float(musical["note_density"].mean()), 2),
    }


def segment_sections(emotions: pd.DataFrame, min_section_s: float = 8.0) -> pd.DataFrame:
    """Heuristic structural segmentation from emotion + novelty (labeled heuristic)."""
    a = emotions["arousal"].values
    v = emotions["valence"].values
    t = emotions["time"].values
    n = len(a)
    min_frames = max(4, int(min_section_s / FRAME_SEC))

    # novelty = local change in the (smoothed) emotion state
    state = np.column_stack([a, v])
    nov = np.zeros(n)
    w = 8  # 4 s context
    for i in range(w, n - w):
        nov[i] = np.linalg.norm(state[i:i + w].mean(0) - state[i - w:i].mean(0))
    # boundaries = novelty peaks, spaced by min_frames; section count scales
    # with duration (~1 section per 20 s, max 6)
    max_sections = int(np.clip(n * FRAME_SEC // 20, 2, 6))
    order = np.argsort(nov)[::-1]
    bounds = [0, n]
    for i in order:
        if nov[i] <= 0:
            break
        if all(abs(i - b) >= min_frames for b in bounds):
            bounds.append(i)
        if len(bounds) >= max_sections + 1:
            break
    bounds = sorted(bounds)

    rows = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        rows.append({
            "section": k + 1,
            "start_s": round(float(t[s]), 1),
            "end_s": round(float(t[min(e, n - 1)]), 1),
            "arousal_mean": round(float(a[s:e].mean()), 3),
            "valence_mean": round(float(v[s:e].mean()), 3),
            "arousal_trend": "rising" if a[s:e][-1] > a[s:e][0] + 0.03
                             else ("falling" if a[s:e][-1] < a[s:e][0] - 0.03 else "stable"),
        })
    return pd.DataFrame(rows)


def find_alerts(emotions: pd.DataFrame,
                high_arousal: float = 0.80,
                abrupt_delta: float = 0.12) -> list[dict]:
    """Rule-based alerts (heuristic): sustained high arousal, abrupt transitions,
    tension spikes. Times in seconds."""
    t = emotions["time"].values
    alerts = []

    a = emotions["arousal"].values
    hi = a >= high_arousal
    if hi.any():
        # sustained = >= 4 s continuous
        run = 0
        for i, h in enumerate(hi):
            run = run + 1 if h else 0
            if run == 8:
                alerts.append({"type": "sustained_high_arousal",
                               "time_s": round(float(t[i - 7]), 1),
                               "detail": f"arousal >= {high_arousal} for 4s+"})
    for col, label in (("arousal", "abrupt_arousal_change"),
                       ("valence", "abrupt_valence_change")):
        d = np.abs(np.diff(emotions[col].values))
        for i in np.where(d >= abrupt_delta)[0]:
            alerts.append({"type": label, "time_s": round(float(t[i]), 1),
                           "detail": f"delta {d[i]:+.2f} in 0.5s"})
    ten = emotions["tension"].values
    thr = ten.mean() + 2 * ten.std()
    for i in np.where(ten >= max(thr, 0.3))[0][:5]:
        alerts.append({"type": "tension_spike", "time_s": round(float(t[i]), 1),
                       "detail": f"tension {ten[i]:+.2f}"})
    # de-duplicate near-simultaneous alerts of the same type
    seen, out = set(), []
    for al in sorted(alerts, key=lambda x: x["time_s"]):
        key = (al["type"], int(al["time_s"] // 4))
        if key not in seen:
            seen.add(key)
            out.append(al)
    return out


def link_events(emotions: pd.DataFrame, musical: pd.DataFrame, top_k: int = 3) -> list[str]:
    """The linking layer: connect emotion peaks to concurrent musical evidence."""
    notes = []
    a = emotions["arousal"].values
    t = emotions["time"].values
    edge = min(4, len(a) // 4)  # ignore 2 s at each end (window-coverage edge)
    peaks = [edge + int(np.argmax(a[edge:len(a) - edge]))]
    for idx in peaks[:top_k]:
        t0 = t[idx]
        m = musical.iloc[max(0, idx - 4):idx + 5]
        base = musical
        evid = []
        if m["note_density"].mean() > base["note_density"].mean() * 1.3:
            evid.append("note-density surge")
        if m["loudness_db"].mean() > base["loudness_db"].mean() + 3:
            evid.append("loudness rise")
        if m["brightness_hz"].mean() > base["brightness_hz"].mean() * 1.25:
            evid.append("brighter spectrum")
        if m["dissonance"].mean() > base["dissonance"].mean() * 1.5:
            evid.append("increased dissonance")
        mmss = f"{int(t0 // 60)}:{int(t0 % 60):02d}"
        if evid:
            notes.append(f"Arousal peak at {mmss} coincides with " + ", ".join(evid) + ".")
        else:
            notes.append(f"Arousal peaks at {mmss}.")
    return notes
