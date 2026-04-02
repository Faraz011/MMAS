from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data.deam import load_deam_annotations, resolve_deam_paths
from .features.symbolic import extract_note_density, get_midi
from .features.targets import build_song_scope, normalize_01, standardize_av_tension
from .models import MMASPaths, MMASScope
from .pipeline.assembly import build_target_table


class MMAS:
    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace).resolve()

    @staticmethod
    def normalize_01(values):
        return normalize_01(values)

    @staticmethod
    def standardize_av_tension(df: pd.DataFrame) -> pd.DataFrame:
        return standardize_av_tension(df)

    def resolve_deam_paths(self, deam_root: str | Path = "deam_data") -> MMASPaths:
        return resolve_deam_paths(workspace=self.workspace, deam_root=deam_root)

    def load_deam_annotations(self, deam_root: str | Path = "deam_data") -> tuple[pd.DataFrame, pd.DataFrame, MMASPaths]:
        return load_deam_annotations(workspace=self.workspace, deam_root=deam_root)

    @staticmethod
    def build_song_scope(arousal_df: pd.DataFrame, valence_df: pd.DataFrame, test_mode: bool = False, test_count: int = 10) -> MMASScope:
        return build_song_scope(arousal_df=arousal_df, valence_df=valence_df, test_mode=test_mode, test_count=test_count)

    @staticmethod
    def get_mert_columns(df: pd.DataFrame) -> list[str]:
        return [column for column in df.columns if column.startswith("MERT_Emb_")]

    @staticmethod
    def get_midi(audio_file: str | Path, cache_dir: str | Path = "mmas_midi_cache"):
        return get_midi(audio_file=audio_file, cache_dir=cache_dir)

    @staticmethod
    def extract_note_density(audio_file: str | Path, step: float = 0.5, cache_dir: str | Path = "mmas_midi_cache"):
        return extract_note_density(audio_file=audio_file, step=step, cache_dir=cache_dir)

    @staticmethod
    def build_target_table(arousal_df: pd.DataFrame, valence_df: pd.DataFrame, test_mode: bool = False, test_count: int = 10) -> pd.DataFrame:
        return build_target_table(arousal_df=arousal_df, valence_df=valence_df, test_mode=test_mode, test_count=test_count)
