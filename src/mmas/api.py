from __future__ import annotations

from pathlib import Path
from inspect import signature

import numpy as np
import pandas as pd

from .data.deam import load_deam_annotations, resolve_deam_paths
from .features.symbolic import extract_note_density, get_midi
from .features.targets import build_song_scope, normalize_01, standardize_av_tension
from .models import MMASAnalysisResult, MMASPaths, MMASScope
from .pipeline.assembly import build_target_table
from .reporting.text_report import generate_audio_report


class MMAS:
    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace).resolve()
        self._audio_dir: Path | None = None
        self._annotations_dir: Path | None = None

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

    def analyze(self, audio_file: str | Path) -> MMASAnalysisResult:
        from .features.acoustic.mert import load_acoustic_mert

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

        mert_df = load_acoustic_mert(str(resolved_audio))
        note_density = self.extract_note_density(str(resolved_audio), step=0.5)

        note_density_arr = np.asarray(note_density if note_density is not None else [], dtype=float)
        if note_density_arr.size == 0:
            note_density_arr = np.zeros(1, dtype=float)

        if mert_df is not None and len(mert_df) > 0:
            if 'MERT_Emb_Norm' in mert_df.columns:
                acoustic_raw = pd.to_numeric(mert_df['MERT_Emb_Norm'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
            else:
                acoustic_raw = np.nanmean(np.abs(mert_df.to_numpy(dtype=float)), axis=1)

            if 'MERT_Emb_01' in mert_df.columns:
                valence_raw = pd.to_numeric(mert_df['MERT_Emb_01'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
            else:
                valence_raw = acoustic_raw
        else:
            acoustic_raw = np.zeros_like(note_density_arr)
            valence_raw = np.zeros_like(note_density_arr)

        min_len = max(1, min(len(acoustic_raw), len(note_density_arr), len(valence_raw)))
        acoustic_raw = acoustic_raw[:min_len]
        note_density_arr = note_density_arr[:min_len]
        valence_raw = valence_raw[:min_len]

        acoustic_norm = normalize_01(acoustic_raw)
        symbolic_norm = normalize_01(note_density_arr)
        valence_norm = normalize_01(valence_raw)

        arousal_series = 0.7 * acoustic_norm + 0.3 * symbolic_norm
        tension_series = normalize_01(np.abs(np.gradient(arousal_series)))

        arousal_score = float(np.clip(np.mean(arousal_series) * 100.0, 0.0, 100.0))
        valence_score = float(np.clip(np.mean(valence_norm) * 100.0, 0.0, 100.0))
        tension_score = float(np.clip(np.mean(tension_series) * 100.0, 0.0, 100.0))

        report = generate_audio_report(
            song_id=resolved_audio.stem,
            arousal_series=arousal_series,
            valence_series=valence_norm,
            tension_series=tension_series,
        )

        features: dict[str, float] = {}
        if mert_df is not None and len(mert_df) > 0:
            for column_name in list(mert_df.columns)[:63]:
                series = pd.to_numeric(mert_df[column_name], errors='coerce').fillna(0.0)
                features[column_name] = float(series.mean())

        feature_idx = 1
        while len(features) < 63 and feature_idx <= 63:
            key = f"Feature_{feature_idx:02d}"
            if key not in features:
                features[key] = float(np.mean(note_density_arr))
            feature_idx += 1

        if len(features) > 63:
            features = dict(list(features.items())[:63])

        return MMASAnalysisResult(
            report=report,
            arousal=arousal_score,
            valence=valence_score,
            tension=tension_score,
            features=features,
            audio_path=str(resolved_audio),
        )
