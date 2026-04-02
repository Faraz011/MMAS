from __future__ import annotations

import pandas as pd

from ..features.targets import build_song_scope


def build_target_table(arousal_df: pd.DataFrame, valence_df: pd.DataFrame, test_mode: bool = False, test_count: int = 10) -> pd.DataFrame:
    scope = build_song_scope(arousal_df=arousal_df, valence_df=valence_df, test_mode=test_mode, test_count=test_count)

    rows: list[dict[str, float | int]] = []
    for song_id in scope.selected_songs:
        a_row = arousal_df[arousal_df["song_id"] == song_id].iloc[0, 1:].dropna().values.astype(float)
        v_row = valence_df[valence_df["song_id"] == song_id].iloc[0, 1:].dropna().values.astype(float)
        length = min(len(a_row), len(v_row))

        for i in range(length):
            rows.append(
                {
                    "Song_ID": int(song_id),
                    "Frame_Index": int(i),
                    "Target_Arousal": float(a_row[i]),
                    "Target_Valence": float(v_row[i]),
                    "Target_Tension": float(a_row[i] - v_row[i]),
                }
            )

    return pd.DataFrame(rows)
