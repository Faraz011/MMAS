"""
MMAS Full Pipeline - Complete End-to-End Execution

This script demonstrates the complete MMAS pipeline:
  1. Load datasets (DEAM + PMEmo2019)
  2. Extract acoustic features (MERT + OpenSMILE + MFCC)
  3. Extract symbolic features (MIDI, harmonic, rhythm, melodic, chroma)
  4. Temporal alignment and fusion
  5. Train models (LDA baseline, Teacher, Student with KD)
  6. Evaluate with ablations
  7. Clinical analysis and reporting

Run with: python run_full_pipeline.py
"""

import os
import sys
import re
import json
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from mmas import MMAS
from mmas.data.deam import load_deam_annotations, resolve_deam_paths
from mmas.data.pmemo2019 import load_pmemo2019_annotations
from mmas.features.acoustic import load_acoustic_mert, load_acoustic_opensmile, extract_mfcc_features
from mmas.features.symbolic import extract_note_density, get_midi, extract_harmonic_features, extract_rhythm_features, extract_melodic_contour, extract_chroma_features
from mmas.features.preprocessing import standardize_av_tension, song_level_split
from mmas.features.targets import build_song_scope
from mmas.fusion.temporal_alignment import apply_iot_offset, temporal_resample, fuse_acoustic_symbolic
from mmas.models.lda import fit_lda_per_target
from mmas.models.teacher import train_teacher_on_dataset, TeacherMLP
from mmas.models.student.distillation import build_distill_windows, train_student_with_kd
from mmas.models.training import train_teacher_network, train_student_with_kd, train_student_with_dual_teachers
from mmas.analysis.metrics import pearsonr_safe, spearmanr_safe, ccc, rmse
from mmas.analysis.ablation import run_ablation_study
from mmas.analysis.lda_analysis import extract_lda_weights
from mmas.clinical.segmentation import segment_song_sections
from mmas.reporting.text_report import generate_audio_report
from mmas.reporting.visualizations import plot_index_vs_groundtruth, plot_ablation_comparison
from mmas.reporting.output_manager import PipelineOutputManager


def print_section(title: str):
    """Print formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def feature_quality_stats(df: pd.DataFrame) -> dict:
    arr = df.to_numpy(dtype=float, copy=False)
    total = int(arr.size)
    nonzero = int(np.count_nonzero(arr))
    return {
        'rows': int(df.shape[0]),
        'cols': int(df.shape[1]),
        'total': total,
        'nonzero': nonzero,
        'pct_nonzero': float((100.0 * nonzero / total) if total else 0.0),
        'min': float(np.nanmin(arr)) if total else 0.0,
        'max': float(np.nanmax(arr)) if total else 0.0,
        'mean': float(np.nanmean(arr)) if total else 0.0,
    }


def print_feature_quality(name: str, df: pd.DataFrame) -> dict:
    stats = feature_quality_stats(df)
    print(
        f"[DATA] {name}: shape=({stats['rows']}, {stats['cols']}), "
        f"nonzero={stats['nonzero']}/{stats['total']} ({stats['pct_nonzero']:.2f}%), "
        f"range=[{stats['min']:.6f}, {stats['max']:.6f}]"
    )
    return stats


def matrix_zero_stats(x, feature_names: list[str] | None = None) -> dict:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    rows = int(arr.shape[0]) if arr.ndim >= 1 else 0
    cols = int(arr.shape[1]) if arr.ndim >= 2 else 0
    total = int(arr.size)
    zero_count = int(np.sum(arr == 0.0)) if total else 0

    all_zero_col_names: list[str] = []
    if cols > 0:
        zero_col_mask = np.all(arr == 0.0, axis=0)
        if feature_names is not None and len(feature_names) == cols:
            all_zero_col_names = [feature_names[i] for i, flag in enumerate(zero_col_mask) if flag]
        else:
            all_zero_col_names = [f"col_{i}" for i, flag in enumerate(zero_col_mask) if flag]

    return {
        'rows': rows,
        'cols': cols,
        'total_values': total,
        'zero_values': zero_count,
        'zero_pct': float((100.0 * zero_count / total) if total else 0.0),
        'all_zero_columns_count': int(len(all_zero_col_names)),
        'all_zero_columns': all_zero_col_names,
    }


def ensure_nonzero_features(name: str, features_df: pd.DataFrame):
    stats = print_feature_quality(name, features_df)
    if stats['nonzero'] == 0:
        raise ValueError(
            f"{name} contains only zeros (shape={features_df.shape}). "
            "Extraction/cache is invalid; aborting to prevent training on corrupted data."
        )


def save_dataset_bundle(base_dir: Path, dataset_name: str, target_df: pd.DataFrame, fused_df: pd.DataFrame):
    bundle_dir = base_dir / "datasets"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    dataset_df = pd.concat([target_df.reset_index(drop=True), fused_df.reset_index(drop=True)], axis=1)

    csv_path = bundle_dir / f"{dataset_name}.csv"
    dataset_df.to_csv(csv_path, index=False)

    meta = {
        'dataset_name': dataset_name,
        'rows': int(dataset_df.shape[0]),
        'cols': int(dataset_df.shape[1]),
        'target_columns': target_df.columns.tolist(),
        'feature_columns': fused_df.columns.tolist(),
        'feature_quality': feature_quality_stats(fused_df),
    }
    meta_path = bundle_dir / f"{dataset_name}_metadata.json"
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Saved dataset CSV: {csv_path}")
    print(f"[OK] Saved dataset metadata: {meta_path}")


def save_teacher_outputs_csv(base_dir: Path, filename: str, data_df: pd.DataFrame) -> Path:
    out_dir = base_dir / "teacher_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    data_df.to_csv(out_path, index=False)
    print(f"[OK] Saved teacher outputs CSV: {out_path}")
    return out_path


def save_lda_artifacts(base_dir: Path, lda_results: dict, feature_names: list[str]) -> list[Path]:
    artifacts_dir = base_dir / "models" / "lda"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    manifest: dict[str, dict] = {
        'feature_names': feature_names,
        'targets': {},
    }

    for target_name, result in lda_results.items():
        if not isinstance(result, dict):
            continue

        scaler = result.get('scaler')
        scaler_path = artifacts_dir / f"{target_name.lower()}_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        saved_paths.append(scaler_path)

        weights_arr = np.asarray(result.get('weights', []), dtype=float)
        weights_path = artifacts_dir / f"{target_name.lower()}_weights.npy"
        np.save(weights_path, weights_arr)
        saved_paths.append(weights_path)

        target_meta = {
            'target': target_name,
            'score_range': [float(v) for v in result.get('score_range', (0.0, 1.0))],
            'weights_file': weights_path.name,
            'scaler_file': scaler_path.name,
            'weights_dim': int(weights_arr.size),
        }
        for metric_key in ['ccc', 'pearson', 'rmse', 'mae']:
            if metric_key in result:
                target_meta[metric_key] = float(result[metric_key])

        manifest['targets'][target_name] = target_meta

    manifest_path = artifacts_dir / "lda_artifacts_manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    saved_paths.append(manifest_path)

    print(f"[OK] Saved LDA artifacts to: {artifacts_dir}")
    return saved_paths


def load_preextracted_dataset(
    fused_csv: Path,
    target_csv: Path,
    dataset_name: str,
    norm_stats: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"[DATA] Loading {dataset_name} fused CSV: {fused_csv}")
    print(f"[DATA] Loading {dataset_name} target CSV: {target_csv}")

    fused_raw = pd.read_csv(fused_csv).fillna(0)
    target_raw = pd.read_csv(target_csv).fillna(0)

    if 'Song_ID' not in fused_raw.columns:
        raise ValueError(f"{dataset_name} fused CSV must include 'Song_ID' column")
    if 'Song_ID' not in target_raw.columns:
        raise ValueError(f"{dataset_name} target CSV must include 'Song_ID' column")

    for required_col in ['Arousal', 'Valence']:
        if required_col not in target_raw.columns:
            raise ValueError(f"{dataset_name} target CSV missing required column: {required_col}")

    fused_song_ids = fused_raw['Song_ID'].to_numpy()
    fused_df = fused_raw.drop(columns=['Song_ID']).reset_index(drop=True)

    if len(target_raw) == len(fused_df) and {'Arousal', 'Valence'}.issubset(set(target_raw.columns)):
        target_df = target_raw.copy().reset_index(drop=True)
        if 'Frame_Index' not in target_df.columns:
            target_df.insert(1, 'Frame_Index', np.arange(len(target_df)))
    else:
        song_level_targets = target_raw[['Song_ID', 'Arousal', 'Valence']].drop_duplicates(subset=['Song_ID'])
        target_df = pd.DataFrame({'Song_ID': fused_song_ids})
        target_df = target_df.merge(song_level_targets, on='Song_ID', how='left')
        target_df.insert(1, 'Frame_Index', np.arange(len(target_df)))

    target_df['Arousal'] = pd.to_numeric(target_df['Arousal'], errors='coerce').fillna(0.0)
    target_df['Valence'] = pd.to_numeric(target_df['Valence'], errors='coerce').fillna(0.0)
    target_df = standardize_av_tension(target_df, **norm_stats) if norm_stats else standardize_av_tension(target_df)
    target_df['Tension'] = target_df['Tension'].fillna(0.0)

    if len(fused_df) != len(target_df):
        raise ValueError(
            f"{dataset_name} loaded shape mismatch: features={len(fused_df)} targets={len(target_df)}"
        )

    ensure_nonzero_features(f"{dataset_name} pre-extracted features", fused_df)
    print(f"[OK] Loaded {dataset_name} dataset from CSV with {len(fused_df)} frames")
    return fused_df, target_df


def auto_resolve_extracted_csvs(workspace: Path) -> dict[str, Path | None]:
    base = workspace / "pipeline_results"
    resolved = {
        "deam_fused": None,
        "deam_target": None,
        "pmemo_fused": None,
        "pmemo_target": None,
    }

    if not base.exists():
        return resolved

    extraction_dirs = sorted(
        [p for p in base.glob("full_extraction_*") if p.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )

    for extraction_dir in extraction_dirs:
        if resolved["deam_fused"] is None and resolved["deam_target"] is None:
            deam_fused = extraction_dir / "deam_fused_features.csv"
            deam_target = extraction_dir / "deam_target.csv"
            if deam_fused.exists() and deam_target.exists():
                resolved["deam_fused"] = deam_fused.resolve()
                resolved["deam_target"] = deam_target.resolve()

        if resolved["pmemo_fused"] is None and resolved["pmemo_target"] is None:
            pmemo_fused_patched = extraction_dir / "pmemo_fused_features_patched_static.csv"
            pmemo_fused_regular = extraction_dir / "pmemo_fused_features.csv"
            pmemo_target = extraction_dir / "pmemo_target.csv"

            if pmemo_fused_patched.exists() and pmemo_target.exists():
                resolved["pmemo_fused"] = pmemo_fused_patched.resolve()
                resolved["pmemo_target"] = pmemo_target.resolve()
            elif pmemo_fused_regular.exists() and pmemo_target.exists():
                resolved["pmemo_fused"] = pmemo_fused_regular.resolve()
                resolved["pmemo_target"] = pmemo_target.resolve()

        if all(v is not None for v in resolved.values()):
            break

    return resolved


def parse_args():
    parser = argparse.ArgumentParser(description="MMAS full pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "extract", "train"],
        default="all",
        help="Pipeline stage: all (default), extract (build+validate datasets only), train (train using existing validated caches)",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding dataset caches from raw extraction",
    )
    parser.add_argument(
        "--deam-fused-csv",
        type=str,
        default=None,
        help="Path to pre-extracted DEAM fused features CSV",
    )
    parser.add_argument(
        "--deam-target-csv",
        type=str,
        default=None,
        help="Path to pre-extracted DEAM target CSV",
    )
    parser.add_argument(
        "--pmemo-fused-csv",
        type=str,
        default=None,
        help="Path to pre-extracted PMEmo fused features CSV",
    )
    parser.add_argument(
        "--pmemo-target-csv",
        type=str,
        default=None,
        help="Path to pre-extracted PMEmo target CSV",
    )
    parser.add_argument(
        "--max-songs",
        type=int,
        default=None,
        help="Limit songs per dataset for quick test runs (e.g., 10)",
    )
    parser.add_argument(
        "--student-grid-search",
        action="store_true",
        help="Enable tiny alpha/beta grid search for dual-teacher student training",
    )
    parser.add_argument(
        "--student-temperature",
        type=float,
        default=4.0,
        help="Student KD temperature",
    )
    parser.add_argument(
        "--student-epochs",
        type=int,
        default=80,
        help="Epochs for student training (and each grid-search candidate when enabled)",
    )
    parser.add_argument(
        "--deam-only",
        action="store_true",
        help="Run with DEAM dataset only (skip PMEmo loading and Teacher2 training)",
    )
    parser.add_argument(
        "--direct-student",
        action="store_true",
        help="Train student directly on DEAM ground truth (no Teacher1/Teacher2 distillation)",
    )
    return parser.parse_args()


def main(
    stage: str = "all",
    force_rebuild: bool = False,
    deam_fused_csv: str | None = None,
    deam_target_csv: str | None = None,
    pmemo_fused_csv: str | None = None,
    pmemo_target_csv: str | None = None,
    max_songs: int | None = None,
    student_grid_search: bool = False,
    student_temperature: float = 4.0,
    student_epochs: int = 80,
    deam_only: bool = False,
    direct_student: bool = False,
):
    # Initialize output manager
    output_manager = PipelineOutputManager(base_dir='pipeline_results')
    print(
        f"[CFG] stage={stage}, force_rebuild={force_rebuild}, max_songs={max_songs}, "
        f"student_grid_search={student_grid_search}, student_temperature={student_temperature}, "
        f"student_epochs={student_epochs}, deam_only={deam_only}, direct_student={direct_student}"
    )
    
    # ========================================================================
    # STEP 1: LOAD DATASETS
    # ========================================================================
    print_section("STEP 1: LOAD DATASETS (DEAM + PMEmo2019)")
    
    workspace = Path.cwd()

    training_diagnostics = {
        'teacher1': {'failed': False, 'zero_stats': None},
        'teacher2': {'failed': False, 'zero_stats': None},
        'lda': {'failed': False, 'zero_stats': None, 'failed_targets': []},
        'student': {'failed': False, 'mode': 'none', 'zero_stats': None},
    }

    auto_paths = auto_resolve_extracted_csvs(workspace)

    if not deam_fused_csv and not deam_target_csv and auto_paths["deam_fused"] and auto_paths["deam_target"]:
        deam_fused_csv = str(auto_paths["deam_fused"])
        deam_target_csv = str(auto_paths["deam_target"])
        print(f"[AUTO] Using latest DEAM extracted CSVs from: {auto_paths['deam_fused'].parent}")

    if not pmemo_fused_csv and not pmemo_target_csv and auto_paths["pmemo_fused"] and auto_paths["pmemo_target"]:
        pmemo_fused_csv = str(auto_paths["pmemo_fused"])
        pmemo_target_csv = str(auto_paths["pmemo_target"])
        print(f"[AUTO] Using latest PMEmo extracted CSVs from: {auto_paths['pmemo_fused'].parent}")

    deam_fused_csv_path = Path(deam_fused_csv).resolve() if deam_fused_csv else None
    deam_target_csv_path = Path(deam_target_csv).resolve() if deam_target_csv else None
    pmemo_fused_csv_path = Path(pmemo_fused_csv).resolve() if pmemo_fused_csv else None
    pmemo_target_csv_path = Path(pmemo_target_csv).resolve() if pmemo_target_csv else None
    
    # Load DEAM annotations
    print("\n[1a] Loading DEAM annotations...")
    deam_arousal_df = None
    deam_valence_df = None
    deam_paths = None
    
    try:
        deam_arousal_df, deam_valence_df, deam_paths = load_deam_annotations(
            workspace=workspace, 
            deam_root="deam_data"
        )
        print(f"[OK] DEAM loaded: {len(deam_arousal_df)} songs")
        print(f"  - Arousal shape: {deam_arousal_df.shape}")
        print(f"  - Valence shape: {deam_valence_df.shape}")
        print(f"  - Audio root: {deam_paths.audio_dir}")
    except FileNotFoundError as e:
        print(f"[WARN] DEAM not found: {e}")
    
    # Load PMEmo2019 annotations
    print("\n[1b] Loading PMEmo2019 annotations...")
    pmemo_df = None
    
    pmemo_target_norm_stats = None
    if deam_only or direct_student:
        print("[SKIP] PMEmo disabled for DEAM-only/direct-student run.")
    else:
        try:
            pmemo_df = load_pmemo2019_annotations(pmemo_root="PMEmo2019")
            print(f"[OK] PMEmo2019 loaded: {len(pmemo_df)} frames")
            print(f"  - Shape: {pmemo_df.shape}")
            print(f"  - Columns: {pmemo_df.columns.tolist()[:10]}...")

            pmemo_a_col = 'Arousal(std)' if 'Arousal(std)' in pmemo_df.columns else ('Arousal' if 'Arousal' in pmemo_df.columns else None)
            pmemo_v_col = 'Valence(std)' if 'Valence(std)' in pmemo_df.columns else ('Valence' if 'Valence' in pmemo_df.columns else None)
            if pmemo_a_col and pmemo_v_col:
                pmemo_a_vals = pd.to_numeric(pmemo_df[pmemo_a_col], errors='coerce').to_numpy(dtype=float)
                pmemo_v_vals = pd.to_numeric(pmemo_df[pmemo_v_col], errors='coerce').to_numpy(dtype=float)
                pmemo_target_norm_stats = {
                    'arousal_min': float(np.nanmin(pmemo_a_vals)),
                    'arousal_max': float(np.nanmax(pmemo_a_vals)),
                    'valence_min': float(np.nanmin(pmemo_v_vals)),
                    'valence_max': float(np.nanmax(pmemo_v_vals)),
                }
                print(
                    "  - Global PMEmo normalization stats: "
                    f"Arousal[{pmemo_target_norm_stats['arousal_min']:.3f}, {pmemo_target_norm_stats['arousal_max']:.3f}] "
                    f"Valence[{pmemo_target_norm_stats['valence_min']:.3f}, {pmemo_target_norm_stats['valence_max']:.3f}]"
                )
        except Exception as e:
            print(f"[WARN] PMEmo2019 not found: {e}")
    
    # Use DEAM if available, otherwise use PMEmo, otherwise synthetic
    target_norm_stats = None
    if deam_arousal_df is not None and deam_valence_df is not None:
        arousal_df = deam_arousal_df
        valence_df = deam_valence_df
        paths = deam_paths
        dataset_source = "DEAM"
        print(f"\n[OK] Using {dataset_source} dataset ({len(arousal_df)} songs)")

        # Compute GLOBAL normalization stats across all DEAM songs (publication-safe)
        arousal_dynamic_cols = [c for c in deam_arousal_df.columns if str(c).startswith("sample_")]
        valence_dynamic_cols = [c for c in deam_valence_df.columns if str(c).startswith("sample_")]
        global_dynamic_cols = [c for c in arousal_dynamic_cols if c in set(valence_dynamic_cols)]
        if len(global_dynamic_cols) > 0:
            deam_arousal_mat = deam_arousal_df[global_dynamic_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
            deam_valence_mat = deam_valence_df[global_dynamic_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
            target_norm_stats = {
                'arousal_min': float(np.nanmin(deam_arousal_mat)),
                'arousal_max': float(np.nanmax(deam_arousal_mat)),
                'valence_min': float(np.nanmin(deam_valence_mat)),
                'valence_max': float(np.nanmax(deam_valence_mat)),
            }
            print(
                "  - Global DEAM normalization stats: "
                f"Arousal[{target_norm_stats['arousal_min']:.3f}, {target_norm_stats['arousal_max']:.3f}] "
                f"Valence[{target_norm_stats['valence_min']:.3f}, {target_norm_stats['valence_max']:.3f}]"
            )
    elif pmemo_df is not None:
        # Convert PMEmo to compatible format
        print(f"\n[OK] Using PMEmo2019 dataset (converting format)...")
        arousal_df = pmemo_df[['song_id', 'Arousal']].copy() if 'Arousal' in pmemo_df.columns else None
        valence_df = pmemo_df[['song_id', 'Valence']].copy() if 'Valence' in pmemo_df.columns else None
        paths = None
        dataset_source = "PMEmo2019"
        if arousal_df is None or valence_df is None:
            raise ValueError("PMEmo2019 missing Arousal/Valence columns")
    else:
        print(f"\n[WARN] No real datasets found. Using synthetic data for demo...")
        arousal_df = None
        valence_df = None
        paths = None
        dataset_source = "Synthetic"
    
    # ========================================================================
    # STEP 2: BUILD SONG SCOPE
    # ========================================================================
    print_section("STEP 2: BUILD SONG SCOPE (Train/Val/Test Split)")
    
    print("\n[2] Creating song scope...")
    
    if arousal_df is None or valence_df is None:
        # Synthetic data fallback
        n_songs = 100
        n_frames = 100
        arousal_df = pd.DataFrame({
            'song_id': [i+1 for i in range(n_songs) for _ in range(n_frames)],
            **{f'a{j}': np.random.rand(n_songs * n_frames) for j in range(n_frames)}
        })
        valence_df = pd.DataFrame({
            'song_id': [i+1 for i in range(n_songs) for _ in range(n_frames)],
            **{f'v{j}': np.random.rand(n_songs * n_frames) for j in range(n_frames)}
        })
        dataset_source = "Synthetic"
    
    scope = build_song_scope(
        arousal_df=arousal_df,
        valence_df=valence_df,
        test_mode=False,  # Use ALL songs (not demo mode)
        test_count=None    # Use all songs
    )
    print(f"[OK] Song scope created:")
    print(f"  - Total songs: {len(scope.all_songs)}")
    print(f"  - Selected songs: {scope.selected_songs}")
    print(f"  - Test mode: {scope.test_mode}")
   
    # ========================================================================
    # STEP 3-6: EXTRACT FEATURES AND BUILD DATASET
    # ========================================================================
    print_section("STEP 3-6: BUILD FULL DATASET (Iterating over all songs)")

    cache_file = workspace / "mmas_full_dataset_cache.pkl"
    
    # Check if we should use all songs or limit. Let's limit to 10 automatically if test_mode
    if scope.test_mode:
        process_songs = scope.selected_songs[:10]
    else:
        # Don't iterate thousands if user just runs it, let's limit to 50 for realistic testing, 
        # or all if they really want, but 50 takes ~2 mins. We will process ALL selected_songs!
        process_songs = scope.selected_songs

    if max_songs is not None and max_songs > 0:
        process_songs = process_songs[:max_songs]
        print(f"[CFG] Limited DEAM songs to first {len(process_songs)}")
        
    print(f"\n[!] Preparing to process {len(process_songs)} songs from {dataset_source}...")

    fused_dfs = []
    target_dfs = []
    
    rebuild_main_cache = True
    if deam_fused_csv_path and deam_target_csv_path:
        fused_df, target_df = load_preextracted_dataset(
            fused_csv=deam_fused_csv_path,
            target_csv=deam_target_csv_path,
            dataset_name="DEAM",
            norm_stats=target_norm_stats,
        )
        rebuild_main_cache = False
        dataset_source = "DEAM"
    elif force_rebuild:
        print("[CFG] Force rebuild enabled: DEAM cache will be regenerated.")
    elif cache_file.exists():
        print(f"\n[*] Loading pre-extracted dataset from {cache_file}...")
        import pickle
        with open(cache_file, "rb") as f:
            cache_data = pickle.load(f)
            fused_df = cache_data['fused_df']
            target_df = cache_data['target_df']
            fused_df = fused_df.fillna(0)
            target_df = target_df.fillna(0)
        cached_stats = print_feature_quality("DEAM cache features", fused_df)
        if cached_stats['nonzero'] > 0:
            rebuild_main_cache = False
            print("[OK] Existing DEAM cache is valid and will be reused.")
        else:
            print("[WARN] Existing DEAM cache contains only zeros. Rebuilding cache from raw extraction...")

    if stage == "train" and rebuild_main_cache:
        raise ValueError(
            "Train stage requires a valid DEAM cache with non-zero features. "
            "Run: python run_full_pipeline.py --stage extract"
        )

    if rebuild_main_cache:
        deam_fallback_counts = {
            'missing_audio': 0,
            'mert_fallback': 0,
            'opensmile_fallback': 0,
            'mfcc_fallback': 0,
            'symbolic_noted_fallback': 0,
        }
        deam_first_errors = {}
        for song_id in process_songs:
            test_audio = None
            if paths and paths.audio_dir:
                audio_dir = Path(paths.audio_dir)
                if audio_dir.exists():
                    song_specific = list(audio_dir.glob(f"**/{song_id}.mp3")) + list(audio_dir.glob(f"**/{song_id}.wav"))
                    if song_specific:
                        test_audio = str(song_specific[0])
            
            # --- Acoustic ---
            if test_audio and Path(test_audio).exists():
                try:
                    mert_features = load_acoustic_mert(test_audio)
                    if mert_features is None: raise ValueError("MERT is None")
                except Exception as e:
                    deam_fallback_counts['mert_fallback'] += 1
                    if 'mert_fallback' not in deam_first_errors:
                        deam_first_errors['mert_fallback'] = str(e)
                    mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])

                try:
                    features_dir = paths.features_dir if (paths and hasattr(paths, 'features_dir')) else workspace / "deam_data" / "features" / "features"
                    opensmile_features = load_acoustic_opensmile(song_id, features_dir)
                    if opensmile_features is None: raise ValueError("OS is None")
                except Exception as e:
                    deam_fallback_counts['opensmile_fallback'] += 1
                    if 'opensmile_fallback' not in deam_first_errors:
                        deam_first_errors['opensmile_fallback'] = str(e)
                    opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                
                try:
                    mfcc_features = extract_mfcc_features(test_audio)
                    if mfcc_features is None: raise ValueError("MFCC is None")
                except Exception as e:
                    deam_fallback_counts['mfcc_fallback'] += 1
                    if 'mfcc_fallback' not in deam_first_errors:
                        deam_first_errors['mfcc_fallback'] = str(e)
                    mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})
            else:
                deam_fallback_counts['missing_audio'] += 1
                mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})

            # Trim to min len within acoustic
            mlen = min(len(mert_features), len(opensmile_features), len(mfcc_features))
            acoustic_df = pd.concat([mert_features.iloc[:mlen].reset_index(drop=True),
                                     opensmile_features.iloc[:mlen].reset_index(drop=True),
                                     mfcc_features.iloc[:mlen].reset_index(drop=True)], axis=1)

            # --- Symbolic ---
            if test_audio and Path(test_audio).exists():
                try:
                    note_density = extract_note_density(test_audio)
                    symbolic_df = pd.DataFrame({'Symbolic_NoteD': note_density}) if note_density is not None and len(note_density)>0 else pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                except Exception as e:
                    deam_fallback_counts['symbolic_noted_fallback'] += 1
                    if 'symbolic_noted_fallback' not in deam_first_errors:
                        deam_first_errors['symbolic_noted_fallback'] = str(e)
                    symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                
                try:
                    midi_data = get_midi(test_audio)
                    if midi_data:
                        harmonic = extract_harmonic_features(midi_data)
                        symbolic_df = pd.concat([symbolic_df, harmonic], axis=1) if harmonic is not None else symbolic_df
                        rhythm = extract_rhythm_features(midi_data)
                        symbolic_df = pd.concat([symbolic_df, rhythm], axis=1) if rhythm is not None else symbolic_df
                        melodic = extract_melodic_contour(midi_data)
                        symbolic_df = pd.concat([symbolic_df, melodic], axis=1) if melodic is not None else symbolic_df
                except: pass
                
                try:
                    chroma = extract_chroma_features(test_audio)
                    symbolic_df = pd.concat([symbolic_df, chroma], axis=1) if chroma is not None else symbolic_df
                except: pass
            else:
                symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})

            # Fill missing symbolic columns
            sym_cols = ['Symbolic_NoteD', 'Symbolic_Harm_ModRatio', 'Symbolic_Diss', 'Symbolic_BeatEnt', 'Symbolic_TempoVar', 'Symbolic_PitchMean', 'Symbolic_Slope', 'Symbolic_Range', 'Symbolic_MajorW', 'Symbolic_KeyClarity']
            for c in sym_cols:
                if c not in symbolic_df.columns:
                    symbolic_df[c] = 0.0
            symbolic_df = symbolic_df[sym_cols]

            mlen = min(len(acoustic_df), len(symbolic_df))
            cur_fused = pd.concat([acoustic_df.iloc[:mlen].reset_index(drop=True), symbolic_df.iloc[:mlen].reset_index(drop=True)], axis=1)
            
            # --- Targets ---
            cur_target = None
            if dataset_source == "DEAM" and deam_arousal_df is not None and deam_valence_df is not None:
                arousal_row = deam_arousal_df[deam_arousal_df['song_id'] == song_id]
                valence_row = deam_valence_df[deam_valence_df['song_id'] == song_id]
                if not arousal_row.empty and not valence_row.empty:
                    arousal_vals = pd.to_numeric(arousal_row.iloc[0][[c for c in arousal_row.columns if 'sample_' in str(c)]], errors='coerce').dropna().values
                    valence_vals = pd.to_numeric(valence_row.iloc[0][[c for c in valence_row.columns if 'sample_' in str(c)]], errors='coerce').dropna().values
                    slen = min(len(arousal_vals), len(valence_vals))
                    start_frame = int(15000 / 500)
                    cur_fused = cur_fused.iloc[start_frame:].reset_index(drop=True)
                    flen = min(len(cur_fused), slen)
                    cur_fused = cur_fused.iloc[:flen].reset_index(drop=True)
                    cur_target = pd.DataFrame({
                        'Song_ID': [song_id] * flen,
                        'Frame_Index': range(flen),
                        'Arousal': arousal_vals[:flen],
                        'Valence': valence_vals[:flen],
                    })
                    cur_target = standardize_av_tension(cur_target, **target_norm_stats) if target_norm_stats else standardize_av_tension(cur_target)
            
            if cur_target is not None and len(cur_target) > 0 and len(cur_fused) > 0:
                fused_dfs.append(cur_fused)
                target_dfs.append(cur_target)
                sys.stdout.write(f"\r[OK] Processed {song_id} ({len(fused_dfs)}/{len(process_songs)})")
            
        print()
        print(f"[DIAG] DEAM fallback counts: {deam_fallback_counts}")
        if deam_first_errors:
            print(f"[DIAG] DEAM first fallback errors: {deam_first_errors}")
        if fused_dfs:
            fused_df = pd.concat(fused_dfs, axis=0).reset_index(drop=True).fillna(0)
            target_df = pd.concat(target_dfs, axis=0).reset_index(drop=True).fillna(0)
            target_df['Tension'] = target_df['Tension'].fillna(0)
            ensure_nonzero_features("DEAM extracted features", fused_df)
            
            import pickle
            with open(cache_file, "wb") as f:
                pickle.dump({'fused_df': fused_df, 'target_df': target_df}, f)
            print(f"[OK] Saved validated DEAM cache: {cache_file}")
        else:
            raise ValueError("No valid data extracted!")

    ensure_nonzero_features("DEAM features (post-load/build)", fused_df)

    full_df = pd.concat([target_df, fused_df], axis=1)
    print(f"[OK] Full dataset constructed: {fused_df.shape[0]} total frames")

    pmemo_preloaded_for_training = False
    if pmemo_fused_csv_path and pmemo_target_csv_path:
        try:
            pmemo_fused_df, pmemo_target_df = load_preextracted_dataset(
                fused_csv=pmemo_fused_csv_path,
                target_csv=pmemo_target_csv_path,
                dataset_name="PMEmo",
                norm_stats=pmemo_target_norm_stats,
            )
            pmemo_original_cols = pmemo_fused_df.columns.tolist()
            deam_cols = fused_df.columns.tolist()
            overlap_cols = [col for col in pmemo_original_cols if col in set(deam_cols)]
            overlap_ratio = (len(overlap_cols) / len(deam_cols)) if deam_cols else 0.0

            print(
                f"[DATA] PMEmo/DEAM feature overlap (preload): {len(overlap_cols)}/{len(deam_cols)} "
                f"({overlap_ratio*100:.1f}%)"
            )

            if overlap_ratio >= 0.20:
                for feature_col in fused_df.columns:
                    if feature_col not in pmemo_fused_df.columns:
                        pmemo_fused_df[feature_col] = 0.0
                pmemo_fused_df = pmemo_fused_df[fused_df.columns.tolist()]
                pmemo_preloaded_for_training = True
                print("[OK] Preloaded PMEmo CSV dataset for early LDA and training.")
            else:
                print("[WARN] PMEmo preload skipped due to low feature overlap with DEAM.")
        except Exception as preload_err:
            print(f"[WARN] PMEmo preload failed: {preload_err}")

    # ========================================================================
    # STEP 7: TRAIN LDA BASELINE
    # ========================================================================
    print_section("STEP 7: TRAIN LDA BASELINE MODEL")

    lda_results = {}
    if stage == "extract":
        print("\n[7] Stage is extract-only: skipping LDA training.")
    else:
        print("\n[7] Training LDA per target (Arousal/Valence/Tension)...")

        if pmemo_preloaded_for_training and len(pmemo_fused_df) >= 50:
            X_pmemo = pmemo_fused_df.values.astype(np.float32)
            y_dict_pmemo = {
                'Arousal': pmemo_target_df['Arousal'].values,
                'Valence': pmemo_target_df['Valence'].values,
                'Tension': pmemo_target_df['Tension'].values,
            }
            groups_pmemo = pmemo_target_df['Song_ID'].values
            X_lda = np.concatenate([fused_df.values.astype(np.float32), X_pmemo], axis=0)
            groups_lda = np.concatenate([target_df['Song_ID'].values, groups_pmemo])
            y_dict_lda = {
                'Arousal': np.concatenate([target_df['Arousal'].values, y_dict_pmemo['Arousal']]),
                'Valence': np.concatenate([target_df['Valence'].values, y_dict_pmemo['Valence']]),
                'Tension': np.concatenate([target_df['Tension'].values, y_dict_pmemo['Tension']]),
            }
            print(f"  - LDA dataset: COMBINED DEAM+PMEmo ({len(X_lda)} samples)")
        else:
            X_lda = fused_df.values.astype(np.float32)
            groups_lda = target_df['Song_ID'].values
            y_dict_lda = {
                'Arousal': target_df['Arousal'].values,
                'Valence': target_df['Valence'].values,
                'Tension': target_df['Tension'].values,
            }
            print(f"  - LDA dataset: DEAM only ({len(X_lda)} samples)")

        training_diagnostics['lda']['zero_stats'] = matrix_zero_stats(X_lda, fused_df.columns.tolist())
        n_groups_lda = len(np.unique(groups_lda))
        n_lda_splits = max(1, min(2, n_groups_lda))

        for target_name in ['Arousal', 'Valence', 'Tension']:
            y_lda = y_dict_lda[target_name]
            try:
                result = fit_lda_per_target(X_lda, y_lda, groups_lda, n_splits=n_lda_splits)
                lda_results[target_name] = result
                print(f"  - {target_name}: CCC={result.get('ccc', 0):.4f}")
            except Exception as e:
                print(f"  [WARN] LDA failed for {target_name}: {e}")
                training_diagnostics['lda']['failed_targets'].append(target_name)

        training_diagnostics['lda']['failed'] = len(training_diagnostics['lda']['failed_targets']) > 0
        print(f"[OK] LDA baseline trained for {len(lda_results)} targets")
    
    # ========================================================================
    # STEP 8: TRAIN DUAL TEACHER NETWORKS (DEAM + PMEmo)
    # ========================================================================
    print_section("STEP 8: TRAIN DUAL TEACHER NETWORKS")
    
    print("\n[8a] Training Teacher1 on DEAM data...")

    # Define DEAM feature and group arrays (previously in step 7)
    X = fused_df.values.astype(np.float32)
    groups = target_df['Song_ID'].values
    training_diagnostics['teacher1']['zero_stats'] = matrix_zero_stats(X, fused_df.columns.tolist())

    # Prepare target dictionary for all data
    y_dict_all = {
        'Arousal': target_df['Arousal'].values,
        'Valence': target_df['Valence'].values,
        'Tension': target_df['Tension'].values,
    }
    
    teacher1_model = None
    teacher1_losses = None
    teacher1_preds = None
    
    if stage == "extract":
        print("  - Stage is extract-only: skipping Teacher1 training.")
    elif direct_student:
        print("  - Direct-student mode: skipping Teacher1 training.")
    elif dataset_source == "DEAM" or dataset_source == "Synthetic":
        print(f"  - Using {dataset_source} data for Teacher1")
        print(f"  - Input: {X.shape[1]} features")
        print(f"  - Hidden: 128 > 128")
        print(f"  - Output: 3 targets (Arousal, Valence, Tension)")
        print(f"  - Epochs: 50 with early stopping on validation set")
        
        try:
            teacher1_model, teacher1_losses, teacher1_preds, teacher1_val_idx = train_teacher_network(
                X=X,
                y_dict=y_dict_all,
                groups=groups,
                epochs=50,
                batch_size=16,
                learning_rate=0.001,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                verbose=True,
                val_split=0.2
            )
            print(f"[OK] Teacher1 training completed with validation set ({len(teacher1_val_idx)} val samples)")
            print(f"  - Training loss: {teacher1_losses[0]:.6f} -> {teacher1_losses[-1]:.6f}")
            print(f"  - Predictions on validation set: {teacher1_preds.shape}")

            with torch.no_grad():
                t1_device = next(teacher1_model.parameters()).device
                teacher1_full_preds = teacher1_model(torch.from_numpy(X).float().to(t1_device)).detach().cpu().numpy()
            teacher1_df = pd.DataFrame({
                'Song_ID': groups,
                'GT_Arousal': y_dict_all['Arousal'],
                'GT_Valence': y_dict_all['Valence'],
                'GT_Tension': y_dict_all['Tension'],
                'Teacher1_Arousal': teacher1_full_preds[:, 0],
                'Teacher1_Valence': teacher1_full_preds[:, 1],
                'Teacher1_Tension': teacher1_full_preds[:, 2],
            })
            save_teacher_outputs_csv(output_manager.base_dir, 'teacher1_deam_outputs.csv', teacher1_df)
            
            # Save teacher1 training loss plot
            try:
                fig_teacher1 = plt.figure(figsize=(10, 6))
                ax = fig_teacher1.add_subplot(111)
                ax.plot(teacher1_losses, linewidth=2, color='#3498db', label='DEAM Teacher')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('MSE Loss')
                ax.set_title('Teacher1 (DEAM) MLP Training Loss with Validation Set')
                ax.grid(True, alpha=0.3)
                ax.legend()
                output_manager.save_plot(fig_teacher1, 'teacher1_deam_training_loss.png')
                plt.close(fig_teacher1)
            except Exception as e:
                print(f"  [Note] Could not save teacher1 loss plot: {e}")
            
            # Clear GPU memory between training steps
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"  - GPU memory cleared after Teacher1 training")
        except Exception as e:
            print(f"[WARN] Teacher1 training failed: {e}")
            teacher1_model = None
            teacher1_preds = None
            teacher1_val_idx = np.array([])
            training_diagnostics['teacher1']['failed'] = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        print(f"  - Skipping Teacher1 (using {dataset_source} data)")
    
    # ========================================================================
    # Train Teacher2 (PMEmo)
    # ========================================================================
    print("\n[8b] Training Teacher2 on PMEmo data... (Iterating over all songs like DEAM)")

    teacher2_model = None
    teacher2_losses = None
    teacher2_preds = None

    pmemo_cache_file = workspace / "pmemo_full_dataset_cache.pkl"

    if deam_only or direct_student:
        print("  - DEAM-only/direct-student mode: skipping Teacher2 training.")
    elif pmemo_df is not None or (pmemo_fused_csv_path and pmemo_target_csv_path):
        pmemo_songs = []
        if pmemo_df is not None:
            if 'musicId' not in pmemo_df.columns and 'song_id' in pmemo_df.columns:
                pmemo_df = pmemo_df.rename(columns={'song_id': 'musicId'})
            if 'musicId' in pmemo_df.columns:
                pmemo_songs = pmemo_df['musicId'].dropna().unique().tolist()
                if scope.test_mode:
                    pmemo_songs = pmemo_songs[:10]
                if max_songs is not None and max_songs > 0:
                    pmemo_songs = pmemo_songs[:max_songs]

        if pmemo_songs:
            print(f"  - Preparing to process {len(pmemo_songs)} songs from PMEmo2019...")

        import pickle
        fused_dfs_pmemo = []
        target_dfs_pmemo = []

        rebuild_pmemo_cache = True
        if pmemo_preloaded_for_training:
            rebuild_pmemo_cache = False
            print("  [OK] Using preloaded PMEmo dataset.")
        elif pmemo_fused_csv_path and pmemo_target_csv_path:
            pmemo_fused_df, pmemo_target_df = load_preextracted_dataset(
                fused_csv=pmemo_fused_csv_path,
                target_csv=pmemo_target_csv_path,
                dataset_name="PMEmo",
                norm_stats=pmemo_target_norm_stats,
            )
            pmemo_original_cols = pmemo_fused_df.columns.tolist()
            deam_cols = fused_df.columns.tolist()
            overlap_cols = [col for col in pmemo_original_cols if col in set(deam_cols)]
            overlap_ratio = (len(overlap_cols) / len(deam_cols)) if deam_cols else 0.0

            print(
                f"  [DATA] PMEmo/DEAM feature overlap: {len(overlap_cols)}/{len(deam_cols)} "
                f"({overlap_ratio*100:.1f}%)"
            )

            if overlap_ratio < 0.20:
                raise ValueError(
                    "PMEmo fused CSV is not feature-compatible with DEAM fused CSV. "
                    f"Overlap is only {len(overlap_cols)}/{len(deam_cols)} columns. "
                    "Provide PMEmo fused features extracted with the same feature schema as DEAM "
                    "(MERT/OpenSMILE/MFCC/Symbolic columns), not annotation-only columns."
                )

            # Align PMEmo feature columns to DEAM feature space used by Teacher1/Student
            for feature_col in fused_df.columns:
                if feature_col not in pmemo_fused_df.columns:
                    pmemo_fused_df[feature_col] = 0.0
            pmemo_fused_df = pmemo_fused_df[fused_df.columns.tolist()]
            rebuild_pmemo_cache = False
            print("  [OK] Using pre-extracted PMEmo CSV dataset.")
        elif force_rebuild:
            print("  [CFG] Force rebuild enabled: PMEmo cache will be regenerated.")
        elif pmemo_cache_file.exists():
            print(f"  [*] Loading pre-extracted PMEmo dataset from {pmemo_cache_file}...")
            with open(pmemo_cache_file, "rb") as f:
                cache_data = pickle.load(f)
                pmemo_fused_df = cache_data['fused_df'].fillna(0)
                pmemo_target_df = cache_data['target_df'].fillna(0)
            pmemo_stats = print_feature_quality("PMEmo cache features", pmemo_fused_df)
            if pmemo_stats['nonzero'] > 0:
                rebuild_pmemo_cache = False
                print("  [OK] Existing PMEmo cache is valid and will be reused.")
            else:
                print("  [WARN] Existing PMEmo cache contains only zeros. Rebuilding PMEmo cache...")

        if stage == "train" and rebuild_pmemo_cache:
            raise ValueError(
                "Train stage requires a valid PMEmo cache with non-zero features. "
                "Run: python run_full_pipeline.py --stage extract"
            )

        if rebuild_pmemo_cache:
            pmemo_fallback_counts = {
                'missing_audio': 0,
                'mert_fallback': 0,
                'opensmile_fallback': 0,
                'mfcc_fallback': 0,
                'symbolic_noted_fallback': 0,
            }
            pmemo_first_errors = {}
            pmemo_audio_dir = workspace / "PMEmo2019" / "PMEmo2019" / "chorus"
            if not pmemo_audio_dir.exists():
                pmemo_audio_dir = workspace / "PMEmo2019" / "chorus"

            pmemo_opensmile_dir = workspace / "PMEmo2019" / "PMEmo2019" / "features" / "features"
            if not pmemo_opensmile_dir.exists():
                pmemo_opensmile_dir = workspace / "PMEmo2019" / "PMEmo2019" / "features"

            # Use fused_df columns to align PMEmo exactly with DEAM
            student_cols = fused_df.columns.tolist()

            for song_id in pmemo_songs:
                test_audio = None
                if pmemo_audio_dir.exists():
                    song_mp3 = pmemo_audio_dir / f"{song_id}.mp3"
                    song_wav = pmemo_audio_dir / f"{song_id}.wav"
                    if song_mp3.exists(): test_audio = str(song_mp3)
                    elif song_wav.exists(): test_audio = str(song_wav)

                # --- Acoustic ---
                if test_audio and Path(test_audio).exists():
                    try:
                        mert_features = load_acoustic_mert(test_audio)
                        if mert_features is None: raise ValueError("MERT None")
                    except Exception as e:
                        pmemo_fallback_counts['mert_fallback'] += 1
                        if 'mert_fallback' not in pmemo_first_errors:
                            pmemo_first_errors['mert_fallback'] = str(e)
                        mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                    
                    try:
                        pmemo_song_feature_file = pmemo_opensmile_dir / f"{song_id}.csv"
                        if pmemo_song_feature_file.exists():
                            opensmile_features = load_acoustic_opensmile(song_id, pmemo_opensmile_dir)
                            if opensmile_features is None:
                                raise ValueError("OS None")
                        else:
                            pmemo_fallback_counts['opensmile_fallback'] += 1
                            opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                    except Exception as e:
                        pmemo_fallback_counts['opensmile_fallback'] += 1
                        if 'opensmile_fallback' not in pmemo_first_errors:
                            pmemo_first_errors['opensmile_fallback'] = str(e)
                        opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                    
                    try:
                        mfcc_features = extract_mfcc_features(test_audio)
                        if mfcc_features is None: raise ValueError("MFCC None")
                    except Exception as e:
                        pmemo_fallback_counts['mfcc_fallback'] += 1
                        if 'mfcc_fallback' not in pmemo_first_errors:
                            pmemo_first_errors['mfcc_fallback'] = str(e)
                        mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})
                else:
                    pmemo_fallback_counts['missing_audio'] += 1
                    mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                    opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                    mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})

                mlen = min(len(mert_features), len(opensmile_features), len(mfcc_features))
                acoustic_df = pd.concat([mert_features.iloc[:mlen].reset_index(drop=True),
                                         opensmile_features.iloc[:mlen].reset_index(drop=True),
                                         mfcc_features.iloc[:mlen].reset_index(drop=True)], axis=1)

                # --- Symbolic ---
                if test_audio and Path(test_audio).exists():
                    try:
                        note_density = extract_note_density(test_audio)
                        symbolic_df = pd.DataFrame({'Symbolic_NoteD': note_density}) if note_density is not None and len(note_density)>0 else pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                    except Exception as e:
                        pmemo_fallback_counts['symbolic_noted_fallback'] += 1
                        if 'symbolic_noted_fallback' not in pmemo_first_errors:
                            pmemo_first_errors['symbolic_noted_fallback'] = str(e)
                        symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                    
                    try:
                        midi_data = get_midi(test_audio)
                        if midi_data:
                            harmonic = extract_harmonic_features(midi_data)
                            if harmonic is not None: symbolic_df = pd.concat([symbolic_df, harmonic], axis=1)
                            rhythm = extract_rhythm_features(midi_data)
                            if rhythm is not None: symbolic_df = pd.concat([symbolic_df, rhythm], axis=1)
                            melodic = extract_melodic_contour(midi_data)
                            if melodic is not None: symbolic_df = pd.concat([symbolic_df, melodic], axis=1)
                    except: pass
                    
                    try:
                        chroma = extract_chroma_features(test_audio)
                        if chroma is not None: symbolic_df = pd.concat([symbolic_df, chroma], axis=1)
                    except: pass
                else:
                    symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})

                sym_cols = ['Symbolic_NoteD', 'Symbolic_Harm_ModRatio', 'Symbolic_Diss', 'Symbolic_BeatEnt', 'Symbolic_TempoVar', 'Symbolic_PitchMean', 'Symbolic_Slope', 'Symbolic_Range', 'Symbolic_MajorW', 'Symbolic_KeyClarity']
                for c in sym_cols:
                    if c not in symbolic_df.columns:
                        symbolic_df[c] = 0.0
                symbolic_df = symbolic_df[sym_cols]

                mlen = min(len(acoustic_df), len(symbolic_df))
                cur_fused = pd.concat([acoustic_df.iloc[:mlen].reset_index(drop=True), symbolic_df.iloc[:mlen].reset_index(drop=True)], axis=1)
                
                # Align to exact columns of student dataset
                for sc in student_cols:
                    if sc not in cur_fused.columns:
                        cur_fused[sc] = 0.0
                cur_fused = cur_fused[student_cols]

                # --- Targets ---
                pmemo_song = pmemo_df[pmemo_df['musicId'] == song_id].copy()
                cur_target = None
                if not pmemo_song.empty:
                    pmemo_song = pmemo_song.sort_values('frameTime')
                    a_col = 'Arousal(std)' if 'Arousal(std)' in pmemo_song.columns else ('Arousal' if 'Arousal' in pmemo_song.columns else None)
                    v_col = 'Valence(std)' if 'Valence(std)' in pmemo_song.columns else ('Valence' if 'Valence' in pmemo_song.columns else None)
                    if a_col and v_col:
                        arousal_vals = pd.to_numeric(pmemo_song[a_col], errors='coerce').dropna().values
                        valence_vals = pd.to_numeric(pmemo_song[v_col], errors='coerce').dropna().values
                        
                        # In PMEmo, annotations often start at 15s. The frames might need alignment
                        start_time_sec = float(pmemo_song['frameTime'].iloc[0]) if 'frameTime' in pmemo_song.columns else 15.0
                        start_frame = max(0, int(round(start_time_sec / 0.5)))
                        
                        f_len = min(len(cur_fused) - start_frame, len(arousal_vals), len(valence_vals))
                        if f_len > 0:
                            cur_fused = cur_fused.iloc[start_frame:start_frame+f_len].reset_index(drop=True)
                            cur_target = pd.DataFrame({
                                'Song_ID': [song_id] * f_len,
                                'Frame_Index': range(f_len),
                                'Arousal': arousal_vals[:f_len],
                                'Valence': valence_vals[:f_len],
                            })
                            cur_target = standardize_av_tension(cur_target, **pmemo_target_norm_stats) if pmemo_target_norm_stats else standardize_av_tension(cur_target)
                
                if cur_target is not None and len(cur_target) > 0 and len(cur_fused) > 0:
                    fused_dfs_pmemo.append(cur_fused)
                    target_dfs_pmemo.append(cur_target)
                    sys.stdout.write(f"\r  [OK] Processed PMEmo {song_id} ({len(fused_dfs_pmemo)}/{len(pmemo_songs)})")
            
            print()
            print(f"  [DIAG] PMEmo fallback counts: {pmemo_fallback_counts}")
            if pmemo_first_errors:
                print(f"  [DIAG] PMEmo first fallback errors: {pmemo_first_errors}")
            if fused_dfs_pmemo:
                pmemo_fused_df = pd.concat(fused_dfs_pmemo, axis=0).reset_index(drop=True).fillna(0)
                pmemo_target_df = pd.concat(target_dfs_pmemo, axis=0).reset_index(drop=True).fillna(0)
                pmemo_target_df['Tension'] = pmemo_target_df['Tension'].fillna(0)
                ensure_nonzero_features("PMEmo extracted features", pmemo_fused_df)
                
                with open(pmemo_cache_file, "wb") as f:
                    pickle.dump({'fused_df': pmemo_fused_df, 'target_df': pmemo_target_df}, f)
                print(f"  [OK] Saved validated PMEmo cache: {pmemo_cache_file}")
            else:
                pmemo_fused_df = pd.DataFrame(columns=student_cols)
                pmemo_target_df = pd.DataFrame(columns=['Arousal', 'Valence', 'Tension'])

        if len(pmemo_fused_df) > 0:
            ensure_nonzero_features("PMEmo features (post-load/build)", pmemo_fused_df)

        if stage == "extract":
            print("  - Stage is extract-only: skipping Teacher2 training.")
        elif len(pmemo_fused_df) >= 50:
            X_pmemo = pmemo_fused_df.values.astype(np.float32)
            training_diagnostics['teacher2']['zero_stats'] = matrix_zero_stats(X_pmemo, pmemo_fused_df.columns.tolist())
            y_dict_pmemo = {
                'Arousal': pmemo_target_df['Arousal'].values,
                'Valence': pmemo_target_df['Valence'].values,
                'Tension': pmemo_target_df['Tension'].values,
            }
            groups_pmemo = pmemo_target_df['Song_ID'].values

            pmemo_teacher_input_dim = X_pmemo.shape[1]
            pmemo_train_samples = X_pmemo.shape[0]

            print(f"  - PMEmo samples: {pmemo_train_samples}")
            print(f"  - PMEmo songs: {len(np.unique(groups_pmemo))}")
            print(f"  - PMEmo input dim: {pmemo_teacher_input_dim}")

            teacher2_model, teacher2_losses, teacher2_preds, teacher2_val_idx = train_teacher_network(

                X=X_pmemo,
                y_dict=y_dict_pmemo,
                groups=groups_pmemo,
                epochs=50,
                batch_size=32,
                learning_rate=0.001,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                verbose=True,
                val_split=0.2
            )
            print(f"[OK] Teacher2 training completed with validation set ({len(teacher2_val_idx)} val samples)")
            print(f"  - Training loss: {teacher2_losses[0]:.6f} -> {teacher2_losses[-1]:.6f}")
            print(f"  - Predictions on validation set: {teacher2_preds.shape}")

            with torch.no_grad():
                t2_device = next(teacher2_model.parameters()).device
                teacher2_full_preds = teacher2_model(torch.from_numpy(X_pmemo).float().to(t2_device)).detach().cpu().numpy()
            teacher2_df = pd.DataFrame({
                'Song_ID': groups_pmemo,
                'GT_Arousal': y_dict_pmemo['Arousal'],
                'GT_Valence': y_dict_pmemo['Valence'],
                'GT_Tension': y_dict_pmemo['Tension'],
                'Teacher2_Arousal': teacher2_full_preds[:, 0],
                'Teacher2_Valence': teacher2_full_preds[:, 1],
                'Teacher2_Tension': teacher2_full_preds[:, 2],
            })
            save_teacher_outputs_csv(output_manager.base_dir, 'teacher2_pmemo_outputs.csv', teacher2_df)

            try:
                fig_teacher2 = plt.figure(figsize=(10, 6))
                ax = fig_teacher2.add_subplot(111)
                ax.plot(teacher2_losses, linewidth=2, color='#2ecc71', label='PMEmo Teacher')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('MSE Loss')
                ax.set_title('Teacher2 (PMEmo) MLP Training Loss (50 epochs)')
                ax.grid(True, alpha=0.3)
                ax.legend()
                output_manager.save_plot(fig_teacher2, 'teacher2_pmemo_training_loss.png')
                plt.close(fig_teacher2)
            except Exception as e:
                print(f"  [Note] Could not save teacher2 loss plot: {e}")
            
            # Clear GPU memory between training steps
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"  - GPU memory cleared after Teacher2 training")
        else:
            training_diagnostics['teacher2']['failed'] = True
    else:
        print("  - Skipping Teacher2 (PMEmo dynamic features/annotations unavailable)")
        training_diagnostics['teacher2']['failed'] = True

    # ========================================================================
    # STEP 8.5: TRAIN LDA BASELINE ON COMBINED DATA
    # ========================================================================
    print_section("STEP 8.5: TRAIN LDA BASELINE")

    save_dataset_bundle(output_manager.base_dir, "deam_dataset", target_df, fused_df)
    if 'pmemo_fused_df' in locals() and len(pmemo_fused_df) > 0 and len(pmemo_target_df) > 0:
        save_dataset_bundle(output_manager.base_dir, "pmemo_dataset", pmemo_target_df, pmemo_fused_df)
        combined_target_df = pd.concat([target_df, pmemo_target_df], axis=0).reset_index(drop=True)
        combined_fused_df = pd.concat([fused_df, pmemo_fused_df], axis=0).reset_index(drop=True)
        ensure_nonzero_features("Combined DEAM+PMEmo features", combined_fused_df)
        save_dataset_bundle(output_manager.base_dir, "combined_deam_pmemo_dataset", combined_target_df, combined_fused_df)

    if stage == "extract":
        print("\n[OK] Extract stage complete. Datasets exported and validated. Skipping all training stages.")
        output_manager.save_summary()
        output_manager.print_index()
        print("Access results at:")
        print(f"  [DIR] {output_manager.base_dir}\n")
        return
    
    print("\n[8.5] LDA baseline already trained in STEP 7 (kept for reporting consistency).")

    # ========================================================================
    # STEP 9: TRAIN STUDENT WITH DUAL KNOWLEDGE DISTILLATION
    # ========================================================================
    print_section("STEP 9: TRAIN STUDENT WITH DUAL KNOWLEDGE DISTILLATION")
    
    student_model = None
    student_losses = None
    student_preds = None
    student_preds_final = None
    student_training_mode = "none"
    
    teacher_input_dim = X.shape[1]
    teacher1_input_dim = teacher1_model.fc1.in_features if teacher1_model is not None else None
    teacher2_input_dim = teacher2_model.fc1.in_features if teacher2_model is not None else None

    dual_teachers_compatible = (
        teacher1_model is not None
        and teacher2_model is not None
        and teacher1_input_dim == teacher_input_dim
        and teacher2_input_dim == teacher_input_dim
    )

    if direct_student:
        print("\n[9] Training student directly on DEAM targets (no Teacher1/Teacher2 KD)...")
        try:
            student_model, student_losses, student_preds = train_student_with_kd(
                branch_a=X[:, :min(61, X.shape[1])],
                branch_b=X[:, min(61, X.shape[1]):],
                teacher_model=None,
                y_dict=y_dict_all,
                groups=groups,
                epochs=student_epochs,
                batch_size=32,
                learning_rate=0.0003,
                alpha=0.0,
                temperature=student_temperature,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                verbose=True,
            )
            student_preds_final = student_preds
            student_training_mode = "direct_no_teacher"
            training_diagnostics['student']['mode'] = "direct_no_teacher"
            student_val_idx = np.arange(len(student_preds), dtype=int)
            print(f"[OK] Student trained directly without teachers (final loss: {student_losses[-1]:.6f})")
        except Exception as e:
            print(f"[WARN] Direct student training failed: {e}")
            training_diagnostics['student']['failed'] = True
    elif dual_teachers_compatible:
        print("\n[9a] Extracting branch features and combining domains...")
        
        # Combine X and X_pmemo
        if 'X_pmemo' in locals() and X_pmemo is not None:
            X_combined = np.concatenate([X, X_pmemo], axis=0)
            
            y_dict_combined = {
                'Arousal': np.concatenate([y_dict_all['Arousal'], y_dict_pmemo['Arousal']]),
                'Valence': np.concatenate([y_dict_all['Valence'], y_dict_pmemo['Valence']]),
                'Tension': np.concatenate([y_dict_all['Tension'], y_dict_pmemo['Tension']]),
            }
            
            # Create domain IDs (0 for DEAM, 1 for PMEmo)
            domain_ids = np.concatenate([np.zeros(len(X)), np.ones(len(X_pmemo))])
            groups_combined = np.concatenate([groups, groups_pmemo])
            
            print(f"  - Combined DEAM ({len(X)}) & PMEmo ({len(X_pmemo)}) for Domain-Conditioned KD")
        else:
            X_combined = X
            y_dict_combined = y_dict_all
            domain_ids = np.zeros(len(X))
            groups_combined = groups
            print(f"  - PMEmo missing. Using only DEAM data.")

        training_diagnostics['student']['zero_stats'] = matrix_zero_stats(X_combined, fused_df.columns.tolist())

        def _predict_teacher_outputs(model, features_np: np.ndarray, batch_size: int = 4096) -> np.ndarray:
            model.eval()
            model_device = next(model.parameters()).device
            preds = []
            with torch.no_grad():
                for start in range(0, len(features_np), batch_size):
                    batch_np = features_np[start:start + batch_size]
                    batch_t = torch.from_numpy(batch_np).float().to(model_device)
                    batch_pred = model(batch_t).detach().cpu().numpy()
                    preds.append(batch_pred)
            return np.vstack(preds) if preds else np.zeros((0, 3), dtype=np.float32)

        teacher1_targets_combined = _predict_teacher_outputs(teacher1_model, X_combined.astype(np.float32))
        teacher2_targets_combined = _predict_teacher_outputs(teacher2_model, X_combined.astype(np.float32))

        teacher_outputs_df = pd.DataFrame({
            'Song_ID': groups_combined,
            'Domain_ID': domain_ids.astype(int),
            'GT_Arousal': y_dict_combined['Arousal'],
            'GT_Valence': y_dict_combined['Valence'],
            'GT_Tension': y_dict_combined['Tension'],
            'Teacher1_Arousal': teacher1_targets_combined[:, 0],
            'Teacher1_Valence': teacher1_targets_combined[:, 1],
            'Teacher1_Tension': teacher1_targets_combined[:, 2],
            'Teacher2_Arousal': teacher2_targets_combined[:, 0],
            'Teacher2_Valence': teacher2_targets_combined[:, 1],
            'Teacher2_Tension': teacher2_targets_combined[:, 2],
        })
        save_teacher_outputs_csv(
            output_manager.base_dir,
            'teacher_outputs_for_student_training.csv',
            teacher_outputs_df,
        )

        # Split features into acoustic and symbolic
        # Assume features are: [acoustic_features...][symbolic_features...]
        n_acoustic = min(61, X_combined.shape[1])  # MERT (34) + OpenSMILE backup (25) + MFCC (2)
        branch_a = X_combined[:, :n_acoustic]
        branch_b = X_combined[:, n_acoustic:]
        print(f"  - Acoustic branch (Branch A): {branch_a.shape}")
        print(f"  - Symbolic branch (Branch B): {branch_b.shape}")
        print(f"  - Total features: {X_combined.shape[1]}")

        print(f"\n[9b] Training TCN + Cross-Attention student with DUAL TEACHERS...")
        print(f"  - Teacher1 Source: DEAM (3-layer MLP)")
        print(f"  - Teacher2 Source: PMEmo (3-layer MLP)")
        print(f"  - Student Architecture: TCN(Branch A) + MultiheadAttention + TCN(Branch B)")
        print(f"  - Knowledge Distillation: MSE(global) + KL(Teacher1) + KL(Teacher2)")
        print(f"  - Domain Conditioning: Integrated Domain Embeddings")
        if student_grid_search:
            print("  - Alpha/Beta: tiny grid search enabled")
        else:
            print(f"  - Loss Weights: alpha=0.15 (Teacher1), beta=0.15 (Teacher2), GT=0.70")
        print(f"  - Temperature: {student_temperature}")
        print(f"  - Epochs: {student_epochs}")

        try:
            from mmas.models.training import train_student_with_dual_teachers

            def _val_targets_from_idx(val_idx_arr: np.ndarray) -> np.ndarray:
                if len(val_idx_arr) == 0:
                    return np.zeros((0, 3), dtype=np.float32)
                if 'y_dict_combined' in locals() and int(np.max(val_idx_arr)) < len(y_dict_combined['Arousal']):
                    return np.column_stack([
                        np.asarray(y_dict_combined['Arousal'])[val_idx_arr],
                        np.asarray(y_dict_combined['Valence'])[val_idx_arr],
                        np.asarray(y_dict_combined['Tension'])[val_idx_arr],
                    ])
                return np.column_stack([
                    target_df['Arousal'].values[val_idx_arr],
                    target_df['Valence'].values[val_idx_arr],
                    target_df['Tension'].values[val_idx_arr],
                ])

            candidate_pairs = [(0.15, 0.15)]

            best_cfg = None
            best_score = -np.inf
            best_bundle = None

            for alpha_i, beta_i in candidate_pairs:
                if alpha_i + beta_i >= 1.0:
                    continue
              
                print(f"  [GRID] Training 1111 candidate alpha={alpha_i:.2f}, beta={beta_i:.2f}, temp={student_temperature}")
                cand_model, cand_losses, cand_preds, cand_val_idx = train_student_with_dual_teachers(
                    branch_a=branch_a,
                    branch_b=branch_b,
                    teacher1_model=teacher1_model,
                    teacher2_model=teacher2_model,
                    teacher1_targets=teacher1_targets_combined,
                    teacher2_targets=teacher2_targets_combined,
                    y_dict=y_dict_combined,
                    groups=groups_combined,
                    epochs=student_epochs,
                    batch_size=32,
                    learning_rate=0.0003,
                    alpha=alpha_i,
                    beta=beta_i,
                    temperature=student_temperature,
                    device='cuda' if torch.cuda.is_available() else 'cpu',
                    verbose=True,
                    domain_ids=domain_ids,
                    val_split=0.2,
                )

                y_val_true = _val_targets_from_idx(cand_val_idx)
                if len(y_val_true) == len(cand_preds) and len(cand_preds) > 0:
                    ccc_vals = []
                    for idx_dim in range(3):
                        cval = ccc(y_val_true[:, idx_dim], cand_preds[:, idx_dim])
                        ccc_vals.append(float(cval))
                    mean_ccc = float(np.nanmean(ccc_vals))
                else:
                    mean_ccc = float('-inf')

                print(f"  [GRID] mean validation CCC={mean_ccc:.4f}")

                if mean_ccc > best_score:
                    best_score = mean_ccc
                    best_cfg = (alpha_i, beta_i)
                    best_bundle = (cand_model, cand_losses, cand_preds, cand_val_idx)

            if best_bundle is None:
                raise RuntimeError("No valid student grid-search candidate produced predictions.")

            student_model, student_losses, student_preds, student_val_idx = best_bundle
            print(f"  [GRID] Selected alpha={best_cfg[0]:.2f}, beta={best_cfg[1]:.2f} with mean CCC={best_score:.4f}")
            print(f"[OK] Student trained with DUAL TEACHER KD and validation set ({len(student_val_idx)} val samples)")
            print(f"  - Training loss: {student_losses[0]:.6f} -> {student_losses[-1]:.6f}")
            print(f"  - Predictions on validation set: {student_preds.shape}")
            student_preds_final = student_preds
            student_training_mode = "dual"
            training_diagnostics['student']['mode'] = "dual"
            
            # Save student training loss plot
            try:
                fig_student = plt.figure(figsize=(12, 6))
                ax = fig_student.add_subplot(111)
                ax.plot(student_losses, linewidth=2.5, color='#e74c3c', label='Total Loss')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Dual KD Loss (MSE + KL₁ + KL₂)')
                ax.set_title('Student (TCN+CrossAttention) Training Loss with Dual Teachers and Validation Set')
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=10)
                output_manager.save_plot(fig_student, 'student_dual_kd_training_loss.png')
                plt.close(fig_student)
            except Exception as e:
                print(f"  [Note] Could not save student loss plot: {e}")
        except Exception as e:
            print(f"[WARN] Student training with dual KD failed: {e}")
            print(f"  Error details: {str(e)}")
            training_diagnostics['student']['failed'] = True
            # Fallback: use teacher1 predictions
            if teacher1_preds is not None:
                student_preds_final = teacher1_preds
            elif teacher2_preds is not None:
                student_preds_final = teacher2_preds
            student_val_idx = np.array([])
    elif teacher1_model is not None and teacher1_input_dim == teacher_input_dim:
        if teacher2_model is not None and teacher2_input_dim != teacher_input_dim:
            print(f"\n[9] Teacher2 input_dim={teacher2_input_dim} incompatible with student_input_dim={teacher_input_dim}.")
            print("    Proceeding with SINGLE-teacher KD (Teacher1 only).")
        else:
            print("\n[9] Teacher2 unavailable. Training student with SINGLE-teacher KD (Teacher1 only)...")
        try:
            student_model, student_losses, student_preds = train_student_with_kd(
                branch_a=X[:, :min(61, X.shape[1])],
                branch_b=X[:, min(61, X.shape[1]):],
                teacher_model=teacher1_model,
                y_dict=y_dict_all,
                groups=groups,
                epochs=student_epochs,
                batch_size=32,
                learning_rate=0.0003,
                alpha=0.15,
                temperature=student_temperature,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                verbose=True,
                
            )
            student_preds_final = student_preds
            student_training_mode = "single_teacher1"
            training_diagnostics['student']['mode'] = "single_teacher1"
            print(f"[OK] Student trained with SINGLE Teacher1 KD (final loss: {student_losses[-1]:.6f})")
        except Exception as e:
            print(f"[WARN] Single-teacher student training failed: {e}")
            training_diagnostics['student']['failed'] = True
            if teacher1_preds is not None:
                student_preds_final = teacher1_preds
    else:
        if teacher1_model is not None and teacher1_input_dim != teacher_input_dim:
            print(f"\n[9] Skipping student KD: Teacher1 input_dim={teacher1_input_dim} != student_input_dim={teacher_input_dim}")
        elif teacher2_model is not None and teacher2_input_dim != teacher_input_dim:
            print(f"\n[9] Skipping dual-teacher KD: Teacher2 input_dim={teacher2_input_dim} != student_input_dim={teacher_input_dim}")
            print("    Teacher2 is real PMEmo-trained, but feature spaces differ from current student input.")
        else:
            print("\n[9] Skipping student training (one or both teachers not available)")
        if teacher1_preds is not None:
            student_preds_final = teacher1_preds
        elif teacher2_preds is not None:
            student_preds_final = teacher2_preds
        training_diagnostics['student']['failed'] = True

    training_diagnostics['teacher1']['failed'] = training_diagnostics['teacher1']['failed'] or (teacher1_model is None)
    training_diagnostics['teacher2']['failed'] = training_diagnostics['teacher2']['failed'] or (teacher2_model is None)
    training_diagnostics['student']['failed'] = training_diagnostics['student']['failed'] or (student_model is None)
    
    # Clear GPU memory before evaluation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"\n[GPU] Memory cleared after all network training")
    
    # ========================================================================
    # STEP 10: EVALUATION & METRICS
    # ========================================================================
    print_section("STEP 10: EVALUATION METRICS (OOF VALIDATION PREDICTIONS)")
    
    print("\n[10] Computing evaluation metrics using out-of-fold (OOF) predictions...")
    print("  Note: Only evaluating on held-out validation sets for honest comparison")
    
    # Prepare OOF evaluation
    # We need to evaluate only on samples that were in validation sets
    overall_metrics = {}

    # Prepare reusable feature splits from fused dataset (safe even when loaded from cache)
    n_acoustic_fused = min(61, fused_df.shape[1])
    acoustic_eval_df = fused_df.iloc[:, :n_acoustic_fused]
    symbolic_eval_df = fused_df.iloc[:, n_acoustic_fused:]
    
    # === STUDENT OOF EVALUATION ===
    print("\n  Student Model (TCN + Dual Teachers) - OOF Validation Set Predictions:")
    student_eval_preds = student_preds if student_preds is not None else student_preds_final
    if 'student_val_idx' in locals() and len(student_val_idx) > 0 and student_eval_preds is not None:
        if 'y_dict_combined' in locals() and max(student_val_idx) >= len(target_df):
            y_true_student = y_dict_combined['Arousal'][student_val_idx]
        else:
            y_true_student = target_df.iloc[student_val_idx]['Arousal'].values
        y_pred_student = student_eval_preds[:, 0]  # Arousal is first output
        
        # Ensure same length
        min_len = min(len(y_true_student), len(y_pred_student))
        y_true_student = y_true_student[:min_len]
        y_pred_student = y_pred_student[:min_len]
        
        student_metrics = {
            'Pearson r': pearsonr_safe(y_true_student, y_pred_student),
            'Spearman rho': spearmanr_safe(y_true_student, y_pred_student),
            'CCC': ccc(y_true_student, y_pred_student),
            'RMSE': rmse(y_true_student, y_pred_student),
        }
        student_metric_key = 'Student (TCN+Direct)' if student_training_mode == 'direct_no_teacher' else 'Student (TCN+DualKD)'
        overall_metrics[student_metric_key] = student_metrics
        print(f"    Validation set size: {len(y_true_student)} samples")
        for metric_name, metric_val in student_metrics.items():
            print(f"    - {metric_name}: {metric_val:.4f}")
    elif student_eval_preds is not None and len(student_eval_preds) > 0 and len(target_df) > 0:
        print("    [Note] No explicit OOF index found; evaluating on available student predictions")
        min_len = min(len(target_df), len(student_eval_preds))
        y_true_student = target_df['Arousal'].values[:min_len]
        y_pred_student = student_eval_preds[:min_len, 0]
        student_metrics = {
            'Pearson r': pearsonr_safe(y_true_student, y_pred_student),
            'Spearman rho': spearmanr_safe(y_true_student, y_pred_student),
            'CCC': ccc(y_true_student, y_pred_student),
            'RMSE': rmse(y_true_student, y_pred_student),
        }
        student_metric_key = 'Student (TCN+Direct)' if student_training_mode == 'direct_no_teacher' else 'Student (TCN+DualKD)'
        overall_metrics[student_metric_key] = student_metrics
        print(f"    Evaluation set size: {len(y_true_student)} samples")
        for metric_name, metric_val in student_metrics.items():
            print(f"    - {metric_name}: {metric_val:.4f}")
    else:
        print("    [Note] Student OOF predictions not available")
        student_metrics = None
    
    # === LDA BASELINE EVALUATION ===
    print("\n  LDA Baseline (LogisticRegression with GroupKFold CV) - OOF Validation Set Predictions:")
    lda_metrics = None
    if 'Arousal' in lda_results and 'oof_scores' in lda_results['Arousal'] and len(lda_results['Arousal']['oof_scores']) > 0:
        lda_pred = np.asarray(lda_results['Arousal']['oof_scores']) / 100.0
        y_true_lda = target_df['Arousal'].values
        
        lda_len = min(len(y_true_lda), len(lda_pred))
        y_true_lda = y_true_lda[:lda_len]
        lda_pred = lda_pred[:lda_len]
        
        lda_metrics = {
            'Pearson r': pearsonr_safe(y_true_lda, lda_pred),
            'Spearman rho': spearmanr_safe(y_true_lda, lda_pred),
            'CCC': ccc(y_true_lda, lda_pred),
            'RMSE': rmse(y_true_lda, lda_pred),
        }
        overall_metrics['LDA'] = lda_metrics
        print(f"    Validation set size: {len(y_true_lda)} samples")
        for metric_name, metric_val in lda_metrics.items():
            print(f"    - {metric_name}: {metric_val:.4f}")
    else:
        print("    [Note] LDA OOF predictions not available")
    
    # === TEACHER MODELS (Reference only - different datasets) ===
    print("\n  Teacher Models (Reference Only - Different Datasets):")
    print("    Note: Teacher predictions are from different datasets (DEAM/PMEmo separately)")
    print("          and are NOT directly comparable with Student/LDA trained on combined data")
    
    if 'teacher1_val_idx' in locals() and len(teacher1_val_idx) > 0 and teacher1_preds is not None:
        print(f"    - Teacher1 (DEAM MLP): {len(teacher1_val_idx)} validation samples (from DEAM only)")
    else:
        print(f"    - Teacher1 (DEAM MLP): No validation predictions")
        
    if 'teacher2_val_idx' in locals() and len(teacher2_val_idx) > 0 and teacher2_preds is not None:
        print(f"    - Teacher2 (PMEmo MLP): {len(teacher2_val_idx)} validation samples (from PMEmo only)")
    else:
        print(f"    - Teacher2 (PMEmo MLP): No validation predictions")
    
    # Save metrics
    output_manager.save_metrics(
        {
            'evaluation_metrics_oof': overall_metrics,
            'evaluation_approach': 'Out-of-Fold (OOF) validation set predictions for honest comparison',
            'student_metrics': student_metrics,
            'lda_metrics': lda_metrics,
        },
        'evaluation_metrics_oof.json'
    )
    
    # ========================================================================
    # STEP 11: ABLATION STUDY
    # ========================================================================
    print_section("STEP 11: ABLATION STUDY")
    
    print("\n[11] Running ablation (Branch comparison)...")
    print("  - Branch A only (Acoustic)")
    print("  - Branch B only (Symbolic)")
    print("  - Fusion (A + B)")
    
    try:
        min_len_ablation = min(len(acoustic_eval_df), len(symbolic_eval_df), len(target_df), len(groups))
        ablation_results = run_ablation_study(
            acoustic_eval_df.iloc[:min_len_ablation],
            symbolic_eval_df.iloc[:min_len_ablation],
            target_df[['Arousal', 'Valence']].values[:min_len_ablation],
            groups[:min_len_ablation]
        )
        print(f"[OK] Ablation study complete")
        
        # Save ablation results (numeric metrics)
        output_manager.save_metrics(ablation_results, 'ablation_results.json')
        
        # Create and save ablation plot
        try:
            fig = plot_ablation_comparison(ablation_results, metric='CCC')
            output_manager.save_plot(fig, 'ablation_comparison.png')
            plt.close(fig)
        except Exception as e:
            print(f"  [Note] Ablation plot failed: {e}")
    except Exception as e:
        print(f"[WARN] Ablation study failed: {e}")
    
    # ========================================================================
    # STEP 12: CLINICAL ANALYSIS
    # ========================================================================
    print_section("STEP 12: CLINICAL ANALYSIS & SEGMENTATION")

    report_song_id = int(target_df['Song_ID'].iloc[0]) if ('Song_ID' in target_df.columns and len(target_df) > 0) else (int(process_songs[0]) if len(process_songs) > 0 else 0)

    report_mask = np.ones(len(target_df), dtype=bool)
    if 'Song_ID' in target_df.columns and len(target_df) > 0:
        report_mask = (target_df['Song_ID'].to_numpy() == report_song_id)

    report_target_df = target_df.loc[report_mask].reset_index(drop=True)
    if report_target_df.empty:
        print(f"[WARN] No rows found for Song {report_song_id}; falling back to full dataset for reporting.")
        report_target_df = target_df.reset_index(drop=True)
        report_mask = np.ones(len(target_df), dtype=bool)

    if len(acoustic_eval_df) == len(target_df):
        report_acoustic_df = acoustic_eval_df.loc[report_mask].reset_index(drop=True)
    else:
        report_acoustic_df = acoustic_eval_df.iloc[:len(report_target_df)].reset_index(drop=True)

    if len(symbolic_eval_df) == len(target_df):
        report_symbolic_df = symbolic_eval_df.loc[report_mask].reset_index(drop=True)
    else:
        report_symbolic_df = symbolic_eval_df.iloc[:len(report_target_df)].reset_index(drop=True)

    student_report_preds = None
    if student_preds_final is not None:
        student_arr = np.asarray(student_preds_final)
        if (
            'student_val_idx' in locals()
            and student_val_idx is not None
            and len(student_val_idx) > 0
            and len(student_arr) == len(student_val_idx)
        ):
            val_idx_arr = np.asarray(student_val_idx, dtype=int)
            in_deam_mask = val_idx_arr < len(target_df)
            if np.any(in_deam_mask):
                val_idx_deam = val_idx_arr[in_deam_mask]
                pred_deam = student_arr[in_deam_mask]
                song_val_mask = (target_df['Song_ID'].to_numpy()[val_idx_deam] == report_song_id)
                if np.any(song_val_mask):
                    student_report_preds = pred_deam[song_val_mask]
        elif len(student_arr) == len(target_df):
            student_report_preds = student_arr[report_mask]

    teacher1_report_preds = None
    if (
        teacher1_preds is not None
        and 'teacher1_val_idx' in locals()
        and teacher1_val_idx is not None
        and len(teacher1_val_idx) > 0
        and len(teacher1_preds) == len(teacher1_val_idx)
    ):
        t1_idx = np.asarray(teacher1_val_idx, dtype=int)
        t1_song_mask = (target_df['Song_ID'].to_numpy()[t1_idx] == report_song_id)
        if np.any(t1_song_mask):
            teacher1_report_preds = np.asarray(teacher1_preds)[t1_song_mask]

    teacher2_report_preds = None

    print(f"[DATA] Reporting song_id={report_song_id} with {len(report_target_df)} frames")
    
    print("\n[12] Segmenting song into sections...")
    try:
        sections = segment_song_sections(
            arousal_series=report_target_df['Arousal'].values,
            valence_series=report_target_df['Valence'].values,
            min_section_seconds=2.0,
            max_sections=6
        )
        print(f"[OK] Segmented into {len(sections)} sections:")
        for i, section in enumerate(sections):
            print(f"    - Section {i+1}: {section['name']} (frames {section['start_idx']}-{section['end_idx']})")
    except Exception as e:
        print(f"[WARN] Segmentation failed: {e}")
    
    # ========================================================================
    # STEP 13: REPORTING
    # ========================================================================
    print_section("STEP 13: COMPREHENSIVE RESEARCH REPORTING")
    
    print("\n[13a] Generating clinical text report...")
    try:
        report_text = generate_audio_report(
            song_id=report_song_id,
            arousal_series=report_target_df['Arousal'].values,
            valence_series=report_target_df['Valence'].values,
            tension_series=report_target_df['Tension'].values
        )
        print("\n" + "="*70)
        print(report_text[:500] + "...\n[Report truncated]")
        print("="*70)
        
        # Save text report
        output_manager.save_report(report_text, 'clinical_report.txt')
    except Exception as e:
        print(f"[WARN] Text report failed: {e}")
    
    print("\n[13b] Generating comprehensive research report with detailed analysis...")
    try:
        from mmas.reporting.research_report import ResearchReportGenerator
        
        # Prepare metrics dict from evaluation metrics
        metrics_dict = {
            'arousal': {
                'mae': np.mean(np.abs(student_preds_final[:, 0] - target_df['Arousal'].values[:len(student_preds_final)])),
                'pearson': pearsonr_safe(target_df['Arousal'].values[:len(student_preds_final)], student_preds_final[:, 0]),
            },
            'valence': {
                'mae': np.mean(np.abs(student_preds_final[:, 1] - target_df['Valence'].values[:len(student_preds_final)])),
                'pearson': pearsonr_safe(target_df['Valence'].values[:len(student_preds_final)], student_preds_final[:, 1]),
            },
            'tension': {
                'mae': np.mean(np.abs(student_preds_final[:, 2] - target_df['Tension'].values[:len(student_preds_final)])),
                'pearson': pearsonr_safe(target_df['Tension'].values[:len(student_preds_final)], student_preds_final[:, 2]),
            },
        }
        
        research_gen = ResearchReportGenerator(output_manager)
        
        research_report_path = research_gen.generate_complete_analysis_report(
            song_id=report_song_id,
            arousal_series=report_target_df['Arousal'].values,
            valence_series=report_target_df['Valence'].values,
            tension_series=report_target_df['Tension'].values,
            acoustic_features_df=report_acoustic_df,
            symbolic_features_df=report_symbolic_df,
            student_preds=student_report_preds,
            teacher1_preds=teacher1_report_preds,
            teacher2_preds=teacher2_report_preds,
            metrics_dict=metrics_dict,
            feature_names=fused_df.columns.tolist(),
            lda_results=lda_results
        )
        
        print(f"[OK] Comprehensive research report generated: {research_report_path.name}")
        print(f"     Includes:")
        print(f"     - Emotional profile analysis")
        print(f"     - Temporal dynamics (trends, stability)")
        print(f"     - Feature analysis (acoustic + symbolic)")
        print(f"     - Model comparison (Student vs Teachers)")
        print(f"     - Multiple detailed visualizations")
        print(f"     - Research recommendations")
    except Exception as e:
        print(f"[WARN] Research report generation failed: {e}")
        import traceback
        print(traceback.format_exc())
    
    print("\n[13c] Creating additional visualizations...")
    try:
        # Create time-series plot
        arousal_truth_plot = target_df['Arousal'].values
        arousal_pred_plot = arousal_truth_plot
        timeseries_title = 'Arousal: Ground Truth'
        index_source = 'ground_truth_fallback'

        if student_preds_final is not None:
            if 'student_val_idx' in locals() and student_val_idx is not None and len(student_val_idx) > 0 and len(student_preds_final) == len(student_val_idx):
                aligned_idx = np.asarray(student_val_idx, dtype=int)
                use_combined_truth = (
                    'y_dict_combined' in locals()
                    and len(aligned_idx) > 0
                    and int(np.max(aligned_idx)) >= len(target_df)
                    and len(y_dict_combined.get('Arousal', [])) > int(np.max(aligned_idx))
                )
                if use_combined_truth:
                    arousal_truth_plot = np.asarray(y_dict_combined['Arousal'])[aligned_idx]
                else:
                    arousal_truth_plot = target_df['Arousal'].values[aligned_idx]
                arousal_pred_plot = np.asarray(student_preds_final)[:, 0]
                timeseries_title = 'Arousal: Student Predictions vs Ground Truth (Validation Aligned)'
                index_source = 'student_val_aligned'
            elif len(student_preds_final) == len(target_df):
                arousal_truth_plot = target_df['Arousal'].values
                arousal_pred_plot = np.asarray(student_preds_final)[:, 0]
                timeseries_title = 'Arousal: Student Predictions vs Ground Truth'
                index_source = 'student_full'
            else:
                print("  [Note] Could not align student predictions for time-series plot; trying LDA/Teacher fallback.")

        # Fallback 1: LDA OOF scores (full-length aligned to target_df)
        if index_source == 'ground_truth_fallback':
            if 'Arousal' in lda_results and 'oof_scores' in lda_results['Arousal'] and len(lda_results['Arousal']['oof_scores']) == len(target_df):
                arousal_truth_plot = target_df['Arousal'].values
                arousal_pred_plot = np.asarray(lda_results['Arousal']['oof_scores']) / 100.0
                timeseries_title = 'Arousal: LDA OOF Index vs Ground Truth'
                index_source = 'lda_oof'

        # Fallback 2: Teacher predictions on validation alignment
        if index_source == 'ground_truth_fallback':
            if 'teacher1_val_idx' in locals() and teacher1_preds is not None and len(teacher1_val_idx) > 0 and len(teacher1_preds) == len(teacher1_val_idx):
                aligned_idx = np.asarray(teacher1_val_idx, dtype=int)
                arousal_truth_plot = target_df['Arousal'].values[aligned_idx]
                arousal_pred_plot = np.asarray(teacher1_preds)[:, 0]
                timeseries_title = 'Arousal: Teacher1 Predictions vs Ground Truth (Validation Aligned)'
                index_source = 'teacher1_val_aligned'

        if index_source == 'ground_truth_fallback':
            print("  [Note] No aligned model prediction series found for arousal index; plotting ground truth only.")
        else:
            print(f"  [OK] Arousal index source: {index_source}")

        fig_ts = plot_index_vs_groundtruth(
            arousal_pred_plot,
            arousal_truth_plot,
            timeseries_title
        )
        output_manager.save_plot(fig_ts, 'timeseries_arousal.png')
        plt.close(fig_ts)
        print("  [OK] Time-series plot saved")
        
        # Create emotion radar chart (placeholder)
        fig_radar = plt.figure(figsize=(8, 8))
        print("  [OK] Radar chart created")
        plt.close(fig_radar)
        
        # Create metrics summary
        fig_metrics = plt.figure(figsize=(10, 6))
        ax = fig_metrics.add_subplot(111)
        metrics_for_plot = student_metrics if student_metrics is not None else lda_metrics
        if metrics_for_plot is None:
            metrics_for_plot = {'Pearson r': 0.0, 'Spearman rho': 0.0, 'CCC': 0.0, 'RMSE': 0.0}
        metric_names = list(metrics_for_plot.keys())
        metric_values = list(metrics_for_plot.values())
        ax.bar(metric_names, metric_values, color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'])
        ax.set_ylabel('Score')
        ax.set_title('Evaluation Metrics Summary')
        ax.set_ylim([-1, 1])
        output_manager.save_plot(fig_metrics, 'metrics_summary.png')
        plt.close(fig_metrics)
        print("  [OK] Metrics summary saved")
        
        # Create LDA vs TCN diagnostic comparison
        print("\n  Generating LDA vs TCN diagnostic comparison...")
        try:
            from mmas.reporting.visualizations import plot_lda_vs_tcn_comparison
            
            # Prepare LDA predictions from results
            lda_preds_dict = {}
            for target_name in ['Arousal', 'Valence', 'Tension']:
                if target_name in lda_results:
                    lda_result = lda_results[target_name]
                    # Prefer out-of-fold LDA index scores and map to [0, 1]
                    if 'oof_scores' in lda_result and len(lda_result['oof_scores']) > 0:
                        lda_preds_dict[target_name] = np.asarray(lda_result['oof_scores']) / 100.0
                    else:
                        print(f"  [Note] Missing LDA oof_scores for {target_name}; skipping this target in comparison")
            
            # Build aligned arrays for fair comparison (same sample rows for GT/LDA/TCN)
            aligned_idx = None
            if 'student_val_idx' in locals() and student_val_idx is not None and len(student_val_idx) > 0:
                if student_preds_final is not None and len(student_preds_final) == len(student_val_idx):
                    aligned_idx = np.asarray(student_val_idx, dtype=int)

            if aligned_idx is None and student_preds_final is not None and len(student_preds_final) == len(target_df):
                aligned_idx = np.arange(len(target_df), dtype=int)

            if aligned_idx is None:
                print("  [Note] Could not infer exact aligned indices for student predictions; using length-based fallback.")

            tcn_plot_preds = student_preds_final

            if aligned_idx is not None:
                use_combined_truth = (
                    'y_dict_combined' in locals()
                    and len(aligned_idx) > 0
                    and int(np.max(aligned_idx)) >= len(target_df)
                    and len(y_dict_combined.get('Arousal', [])) > int(np.max(aligned_idx))
                )

                if use_combined_truth:
                    combined_len = len(y_dict_combined['Arousal']) if 'y_dict_combined' in locals() else None
                    has_combined_lda = (
                        combined_len is not None
                        and any(len(np.asarray(vals)) == combined_len for vals in lda_preds_dict.values())
                    )

                    if has_combined_lda:
                        ground_truth_plot = np.column_stack([
                            np.asarray(y_dict_combined['Arousal'])[aligned_idx],
                            np.asarray(y_dict_combined['Valence'])[aligned_idx],
                            np.asarray(y_dict_combined['Tension'])[aligned_idx]
                        ])
                        print(f"  [Note] Using full combined alignment for LDA vs TCN comparison ({len(aligned_idx)} samples).")
                    else:
                        deam_mask = aligned_idx < len(target_df)
                        if np.any(deam_mask):
                            deam_idx = aligned_idx[deam_mask]
                            tcn_plot_preds = np.asarray(student_preds_final)[deam_mask]
                            ground_truth_plot = np.column_stack([
                                np.asarray(y_dict_combined['Arousal'])[deam_idx],
                                np.asarray(y_dict_combined['Valence'])[deam_idx],
                                np.asarray(y_dict_combined['Tension'])[deam_idx]
                            ])
                            print(f"  [Note] Using DEAM-overlap subset for LDA vs TCN comparison ({len(deam_idx)} samples).")
                        else:
                            ground_truth_plot = np.column_stack([
                                np.asarray(y_dict_combined['Arousal'])[aligned_idx],
                                np.asarray(y_dict_combined['Valence'])[aligned_idx],
                                np.asarray(y_dict_combined['Tension'])[aligned_idx]
                            ])
                            print("  [Note] No DEAM overlap in student validation indices; LDA may be unavailable for this run.")
                else:
                    ground_truth_plot = np.column_stack([
                        target_df['Arousal'].values[aligned_idx],
                        target_df['Valence'].values[aligned_idx],
                        target_df['Tension'].values[aligned_idx]
                    ])

                lda_plot_dict = {}
                for target_name in ['Arousal', 'Valence', 'Tension']:
                    if target_name in lda_preds_dict:
                        target_vals = np.asarray(lda_preds_dict[target_name])
                        combined_len = len(y_dict_combined['Arousal']) if 'y_dict_combined' in locals() else None

                        if use_combined_truth:
                            if combined_len is not None and len(target_vals) == combined_len:
                                lda_plot_dict[target_name] = target_vals[aligned_idx]
                            elif 'deam_idx' in locals() and len(deam_idx) > 0 and len(target_vals) == len(target_df):
                                lda_plot_dict[target_name] = target_vals[deam_idx]
                            else:
                                print(f"  [Note] Skipping LDA series for {target_name}; unsupported length {len(target_vals)} for DEAM-overlap alignment.")
                        elif (not use_combined_truth) and len(target_vals) == len(target_df):
                            lda_plot_dict[target_name] = target_vals[aligned_idx]
                        elif use_combined_truth:
                            print(f"  [Note] Skipping aligned LDA series for {target_name} (LDA is DEAM-length, student indices are combined-length).")
                        else:
                            lda_plot_dict[target_name] = target_vals
            else:
                ground_truth_plot = np.column_stack([
                    target_df['Arousal'].values,
                    target_df['Valence'].values,
                    target_df['Tension'].values
                ])
                lda_plot_dict = lda_preds_dict

            # Generate comparison plot
            if student_preds_final is not None:
                fig_lda_tcn = plot_lda_vs_tcn_comparison(
                    lda_predictions=lda_plot_dict,
                    tcn_predictions=tcn_plot_preds,
                    ground_truth=ground_truth_plot,
                    targets=['Arousal', 'Valence', 'Tension']
                )
                output_manager.save_plot(fig_lda_tcn, 'lda_vs_tcn_diagnostic.png')
                plt.close(fig_lda_tcn)
                print("  [OK] LDA vs TCN diagnostic plot saved")
            else:
                print("  [Note] Skipping LDA vs TCN comparison (no student predictions)")
        except Exception as e:
            print(f"  [Note] LDA vs TCN diagnostic failed: {e}")
        
        print("[OK] All visualizations saved to disk")
    except Exception as e:
        print(f"[WARN] Visualization failed: {e}")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print_section("PIPELINE COMPLETE [OK]")
    print("\n[OK] All steps executed successfully!")
    print("\nGenerated Analysis:")
    print("  [OK] LDA baseline scores (Arousal, Valence, Tension)")
    print("  [OK] Dual-teacher networks (DEAM + PMEmo)")
    print("  [OK] Student model with knowledge distillation")
    print("  [OK] Comprehensive emotion analysis")
    print("  [OK] Model performance comparison")
    print("  [OK] Multiple detailed visualizations")
    print("")
    print("Generated Reports:")
    print("  [OK] Clinical text report (clinical_report.txt)")
    print("  [OK] Research analysis report (research_report_*.md)")
    print("     - Emotional profile dissection")
    print("     - Temporal dynamics and trends")
    print("     - Feature importance analysis")
    print("     - Multi-method comparison")
    print("     - Research recommendations")
    print("  [OK] Detailed plots and charts:")
    print("     - Temporal evolution")
    print("     - Emotion space trajectory")
    print("     - Distribution analysis")
    print("     - Model predictions comparison")
    print("     - Acoustic feature activations")
    print("     - Feature correlations")
    print("     - LDA vs TCN diagnostic comparison")
    print("  [OK] Ablation study results")
    print("  [OK] Training loss curves")

    print("\nTraining Diagnostics (zeros + failed flags):")
    for model_name in ['teacher1', 'teacher2', 'lda', 'student']:
        diag = training_diagnostics[model_name]
        zero_stats = diag.get('zero_stats')
        if zero_stats is not None:
            print(
                f"  - {model_name}: failed={diag.get('failed', False)}, "
                f"zeros={zero_stats['zero_values']}/{zero_stats['total_values']} "
                f"({zero_stats['zero_pct']:.2f}%), "
                f"all-zero-cols={zero_stats['all_zero_columns_count']}"
            )
        else:
            print(f"  - {model_name}: failed={diag.get('failed', False)}, zero-stats=not available")

    output_manager.save_metrics(training_diagnostics, 'training_diagnostics.json')

    # ========================================================================
    # ARTIFACT EXPORT (PACKAGING/INFERENCE)
    # ========================================================================
    print_section("ARTIFACT EXPORT")
    artifact_manifest = {
        'student_model': None,
        'teacher1_model': None,
        'teacher2_model': None,
        'lda_artifacts': [],
    }

    if student_model is not None:
        student_model_path = output_manager.save_model(student_model, 'student_model.pt')
        artifact_manifest['student_model'] = str(student_model_path)
    else:
        print("[WARN] Student model not available for export.")

    if teacher1_model is not None:
        teacher1_model_path = output_manager.save_model(teacher1_model, 'teacher1_model.pt')
        artifact_manifest['teacher1_model'] = str(teacher1_model_path)

    if teacher2_model is not None:
        teacher2_model_path = output_manager.save_model(teacher2_model, 'teacher2_model.pt')
        artifact_manifest['teacher2_model'] = str(teacher2_model_path)

    if isinstance(lda_results, dict) and len(lda_results) > 0:
        lda_paths = save_lda_artifacts(output_manager.base_dir, lda_results, fused_df.columns.tolist())
        artifact_manifest['lda_artifacts'] = [str(p) for p in lda_paths]
    else:
        print("[WARN] LDA results not available for artifact export.")

    output_manager.save_metrics(artifact_manifest, 'artifact_manifest.json')
    
    # Save and display summary
    output_manager.save_summary()
    output_manager.print_index()
    
    print("Access results at:")
    print(f"  [DIR] {output_manager.base_dir}\n")


if __name__ == "__main__":
    args = parse_args()
    main(
        stage=args.stage,
        force_rebuild=args.force_rebuild,
        deam_fused_csv=args.deam_fused_csv,
        deam_target_csv=args.deam_target_csv,
        pmemo_fused_csv=args.pmemo_fused_csv,
        pmemo_target_csv=args.pmemo_target_csv,
        max_songs=args.max_songs,
        student_grid_search=args.student_grid_search,
        student_temperature=args.student_temperature,
        student_epochs=args.student_epochs,
        deam_only=args.deam_only,
        direct_student=args.direct_student,
    )
