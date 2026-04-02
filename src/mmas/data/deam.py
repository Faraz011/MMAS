from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..exceptions import DatasetNotFoundError
from ..models import MMASPaths


def _score_annotation_path(path: Path) -> int:
    text = str(path).lower()
    score = 0
    if "dynamic" in text:
        score += 3
    if "annotations" in text:
        score += 2
    if "averaged per song" in text:
        score += 1
    return score


def resolve_deam_paths(workspace: str | Path = ".", deam_root: str | Path = "deam_data") -> MMASPaths:
    workspace_path = Path(workspace).resolve()
    root = (workspace_path / deam_root).resolve()
    if not root.exists():
        raise DatasetNotFoundError(f"DEAM root not found: {root}")

    arousal_candidates = list(root.rglob("arousal.csv"))
    valence_candidates = list(root.rglob("valence.csv"))
    if not arousal_candidates or not valence_candidates:
        raise DatasetNotFoundError("Could not locate arousal.csv/valence.csv under DEAM root.")

    arousal_csv = sorted(arousal_candidates, key=_score_annotation_path, reverse=True)[0]
    valence_csv = sorted(valence_candidates, key=_score_annotation_path, reverse=True)[0]
    annotations_dir = arousal_csv.parent

    mp3_candidates = list(root.rglob("*.mp3"))
    if not mp3_candidates:
        raise DatasetNotFoundError("No .mp3 files found under DEAM root.")

    audio_counts: dict[Path, int] = {}
    for path in mp3_candidates:
        audio_counts[path.parent] = audio_counts.get(path.parent, 0) + 1
    audio_dir = max(audio_counts.items(), key=lambda item: item[1])[0]

    feature_csvs = [p for p in root.rglob("*.csv") if p.name not in {"arousal.csv", "valence.csv"}]
    feature_dirs = [p.parent for p in feature_csvs if "feature" in str(p.parent).lower()]

    if feature_dirs:
        feature_counts: dict[Path, int] = {}
        for directory in feature_dirs:
            feature_counts[directory] = feature_counts.get(directory, 0) + 1
        features_dir = max(feature_counts.items(), key=lambda item: item[1])[0]
    else:
        features_dir = root

    return MMASPaths(
        audio_dir=audio_dir,
        annotations_dir=annotations_dir,
        features_dir=features_dir,
        arousal_csv=arousal_csv,
        valence_csv=valence_csv,
    )


def load_deam_annotations(workspace: str | Path = ".", deam_root: str | Path = "deam_data") -> tuple[pd.DataFrame, pd.DataFrame, MMASPaths]:
    paths = resolve_deam_paths(workspace=workspace, deam_root=deam_root)
    arousal_df = pd.read_csv(paths.arousal_csv)
    valence_df = pd.read_csv(paths.valence_csv)
    return arousal_df, valence_df, paths
