from __future__ import annotations

from pathlib import Path
from inspect import signature
from typing import TYPE_CHECKING

import pandas as pd

from .data.deam import load_deam_annotations, resolve_deam_paths
from .features.symbolic import extract_note_density, get_midi
from .features.targets import build_song_scope, normalize_01, standardize_av_tension
from .models import MMASPaths, MMASScope
from .pipeline.assembly import build_target_table

if TYPE_CHECKING:
    from .tool import MMASAnalysis, MMASEngine


class MMAS:
    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace).resolve()
        self._audio_dir: Path | None = None
        self._annotations_dir: Path | None = None
        self._engine: "MMASEngine | None" = None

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
        try:
            params = signature(extract_note_density).parameters
            if 'cache_dir' in params:
                return extract_note_density(audio_file=audio_file, step=step, cache_dir=cache_dir)
            return extract_note_density(audio_file, step=step)
        except TypeError:
            return extract_note_density(audio_file, step=step)

    @staticmethod
    def build_target_table(arousal_df: pd.DataFrame, valence_df: pd.DataFrame, test_mode: bool = False, test_count: int = 10) -> pd.DataFrame:
        return build_target_table(arousal_df=arousal_df, valence_df=valence_df, test_mode=test_mode, test_count=test_count)

    def fit(self, audio_dir: str | Path, annotations_dir: str | Path | None = None):
        self._audio_dir = Path(audio_dir).resolve()
        self._annotations_dir = Path(annotations_dir).resolve() if annotations_dir is not None else None
        return self

    def analyze(self, audio_file: str | Path, bundle_path: str | Path | None = None) -> "MMASAnalysis":
        """Analyze one audio file into a validated emotion trajectory + song dissection.

        Delegates to the trained joint-model inference engine (the same path as
        ``mmas.tool.analyze``) and returns a rich :class:`~mmas.tool.MMASAnalysis`
        with per-0.5 s arousal/valence/tension estimates, uncertainty, measured
        musical timelines, and a self-contained HTML report.

        Paths are resolved as before: an existing path is used directly;
        otherwise it is looked up under the ``audio_dir`` passed to :meth:`fit`.
        The engine (and MERT model) is loaded once and reused across calls.
        """
        from .tool.engine import MMASEngine

        requested_path = Path(audio_file)
        if requested_path.exists():
            resolved_audio = requested_path.resolve()
        elif self._audio_dir is not None:
            candidate = (self._audio_dir / requested_path).resolve()
            if not candidate.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_file}")
            resolved_audio = candidate
        else:
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        if self._engine is None:
            self._engine = MMASEngine(bundle_path=bundle_path)
        return self._engine.analyze(resolved_audio)
