from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class MMASPaths:
    audio_dir: Path
    annotations_dir: Path
    features_dir: Path
    arousal_csv: Path
    valence_csv: Path


@dataclass(frozen=True)
class MMASScope:
    all_songs: Sequence[int]
    selected_songs: Sequence[int]
    test_mode: bool


@dataclass(frozen=True)
class MMASAnalysisResult:
    report: str
    arousal: float
    valence: float
    tension: float
    features: dict[str, float]
    audio_path: str
