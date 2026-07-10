"""Machine learning models for emotion analysis."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class MMASPaths:
    """Paths to MMAS data directories and files."""
    audio_dir: Path
    annotations_dir: Path
    features_dir: Path
    arousal_csv: Path
    valence_csv: Path


@dataclass(frozen=True)
class MMASScope:
    """Song scope for train/val/test split."""
    all_songs: Sequence[int]
    selected_songs: Sequence[int]
    test_mode: bool


@dataclass(frozen=True)
class MMASAnalysisResult:
    """High-level analysis output for easy MMAS API usage."""
    report: str
    arousal: float
    valence: float
    tension: float
    features: dict[str, float]
    audio_path: str


# Research/training models pull heavy deps (sklearn, torch). Load them lazily so
# `import mmas` and the inference tool only require what they actually use.
_LAZY = {
    "fit_lda_per_target": ".lda",
    "TeacherMLP": ".teacher",
    "train_teacher_on_dataset": ".teacher",
    "TCNCrossAttentionStudent": ".student",
    "train_student_with_kd": ".student",
    "predict_student_bundle": ".student",
}


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    return getattr(import_module(module, __name__), name)


__all__ = [
    'MMASPaths',
    'MMASScope',
    'MMASAnalysisResult',
    'fit_lda_per_target',
    'TeacherMLP',
    'train_teacher_on_dataset',
    'TCNCrossAttentionStudent',
    'train_student_with_kd',
    'predict_student_bundle',
]
