from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..models import MMASScope


def normalize_01(values: Iterable[float], value_min: float | None = None, value_max: float | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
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
    out = df.copy()

    if "Song_ID" not in out.columns and "song_id" in out.columns:
        out["Song_ID"] = out["song_id"]
    if "Song_ID" not in out.columns and "musicId" in out.columns:
        out["Song_ID"] = out["musicId"]

    if "Arousal" not in out.columns:
        for col in ("Arousal(mean)", "Arousal(std)", "Target_Arousal", "MMAS_Arousal"):
            if col in out.columns:
                out["Arousal"] = out[col]
                break

    if "Valence" not in out.columns:
        for col in ("Valence(mean)", "Valence(std)", "Target_Valence", "MMAS_Valence"):
            if col in out.columns:
                out["Valence"] = out[col]
                break

    if "Arousal" not in out.columns or "Valence" not in out.columns:
        raise ValueError("Could not map Arousal/Valence columns in provided DataFrame.")

    out["Arousal"] = normalize_01(out["Arousal"].values, arousal_min, arousal_max)
    out["Valence"] = normalize_01(out["Valence"].values, valence_min, valence_max)
    out["Tension"] = np.clip(out["Arousal"] - out["Valence"], -1.0, 1.0)
    return out


def build_song_scope(arousal_df: pd.DataFrame, valence_df: pd.DataFrame, test_mode: bool = False, test_count: int = 10) -> MMASScope:
    arousal_ids = set(arousal_df["song_id"].values)
    valence_ids = set(valence_df["song_id"].values)
    all_songs = sorted(arousal_ids & valence_ids)
    selected = all_songs[:test_count] if test_mode else all_songs
    if not selected:
        raise ValueError("No overlapping songs found in arousal/valence annotations.")
    return MMASScope(all_songs=all_songs, selected_songs=selected, test_mode=test_mode)
