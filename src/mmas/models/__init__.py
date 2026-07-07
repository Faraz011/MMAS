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


from .lda import fit_lda_per_target
from .teacher import TeacherMLP, train_teacher_on_dataset
from .student import (
    TCNCrossAttentionStudent,
    train_student_with_kd,
    predict_student_bundle,
)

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
