from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd

from mmas.data.deam import load_deam_annotations
from mmas.data.pmemo2019 import load_pmemo2019_annotations
from mmas.features.acoustic.mert import load_acoustic_mert
from mmas.features.acoustic.opensmile import load_acoustic_opensmile
from mmas.features.acoustic.opensmile import ACOUSTIC_FEATURE_MAP
from mmas.features.acoustic.mfcc import extract_mfcc_features
from mmas.features.symbolic import (
    extract_note_density,
    get_midi,
    extract_harmonic_features,
    extract_rhythm_features,
    extract_melodic_contour,
    extract_chroma_features,
)


def stats(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {
            "rows": 0,
            "cols": 0,
            "total": 0,
            "nonzero": 0,
            "pct_nonzero": 0.0,
            "min": None,
            "max": None,
            "mean": None,
        }

    arr = df.to_numpy(dtype=float, copy=False)
    total = int(arr.size)
    nonzero = int(np.count_nonzero(arr))
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "total": total,
        "nonzero": nonzero,
        "pct_nonzero": float((100.0 * nonzero / total) if total else 0.0),
        "min": float(np.nanmin(arr)) if total else None,
        "max": float(np.nanmax(arr)) if total else None,
        "mean": float(np.nanmean(arr)) if total else None,
    }


def extract_symbolic_features(audio_file: str, mlen: int) -> pd.DataFrame:
    """Extract all symbolic features for a song."""
    sym_cols = [
        "Symbolic_NoteD",
        "Symbolic_Harm_ModRatio",
        "Symbolic_Diss",
        "Symbolic_BeatEnt",
        "Symbolic_TempoVar",
        "Symbolic_PitchMean",
        "Symbolic_Slope",
        "Symbolic_Range",
        "Symbolic_MajorW",
        "Symbolic_KeyClarity",
    ]
    
    # Initialize with zeros
    symbolic_df = pd.DataFrame({col: np.zeros(mlen) for col in sym_cols})
    
    try:
        note_density = extract_note_density(audio_file)
        if note_density is not None and len(note_density) > 0:
            symbolic_df["Symbolic_NoteD"] = note_density[:mlen]
    except Exception as e:
        pass
    
    try:
        midi_data = get_midi(audio_file)
        if midi_data:
            harmonic = extract_harmonic_features(midi_data)
            if harmonic is not None:
                for col in harmonic.columns:
                    if col in sym_cols:
                        symbolic_df[col] = harmonic[col].values[:mlen]
            
            rhythm = extract_rhythm_features(midi_data)
            if rhythm is not None:
                for col in rhythm.columns:
                    if col in sym_cols:
                        symbolic_df[col] = rhythm[col].values[:mlen]
            
            melodic = extract_melodic_contour(midi_data)
            if melodic is not None:
                for col in melodic.columns:
                    if col in sym_cols:
                        symbolic_df[col] = melodic[col].values[:mlen]
    except Exception as e:
        pass
    
    try:
        chroma = extract_chroma_features(audio_file)
        if chroma is not None:
            for col in chroma.columns:
                if col in sym_cols:
                    symbolic_df[col] = chroma[col].values[:mlen]
    except Exception as e:
        pass
    
    return symbolic_df[sym_cols]


def extract_acoustic_features(audio_file: str, song_id: int, features_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Extract all acoustic features for a song. Returns (mert, opensmile, mfcc, mlen)."""
    mert_df = load_acoustic_mert(audio_file)
    opensmile_df = load_acoustic_opensmile(song_id, features_dir)
    mfcc_df = extract_mfcc_features(audio_file)

    available_lens = [len(df) for df in (mert_df, mfcc_df) if df is not None and len(df) > 0]
    if opensmile_df is not None and len(opensmile_df) > 1:
        available_lens.append(len(opensmile_df))

    mlen = min(available_lens) if available_lens else 0
    if mlen <= 0:
        return None, None, None, 0

    if opensmile_df is None or len(opensmile_df) == 0:
        opensmile_cols = ["frametime"]
        for feature_name in ACOUSTIC_FEATURE_MAP:
            opensmile_cols.append(feature_name)
            opensmile_cols.append(f"{feature_name}_Std")
        opensmile_df = pd.DataFrame({col: np.zeros(mlen) for col in opensmile_cols})
    elif len(opensmile_df) == 1 and mlen > 1:
        opensmile_df = pd.DataFrame(
            np.repeat(opensmile_df.to_numpy(dtype=float), mlen, axis=0),
            columns=opensmile_df.columns,
        )

    # Align to mlen
    if mert_df is not None:
        mert_df = mert_df.iloc[:mlen].reset_index(drop=True)
    if opensmile_df is not None:
        opensmile_df = opensmile_df.iloc[:mlen].reset_index(drop=True)
    if mfcc_df is not None:
        mfcc_df = mfcc_df.iloc[:mlen].reset_index(drop=True)
    
    return mert_df, opensmile_df, mfcc_df, mlen


def process_pmemo_dataset(
    pmemo_df: pd.DataFrame,
    song_ids: list,
    arousal_vals: dict,
    valence_vals: dict,
    out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Process PMEmo using pre-extracted features from CSV."""
    fused_dfs = []
    target_dfs = []
    
    total_songs = len(song_ids)
    extracted = 0
    failed = 0
    
    print(f"\n[*] Processing pmemo: {total_songs} songs (using pre-extracted features)")
    print(f"[DEBUG] PMEmo data shape: {pmemo_df.shape}")
    
    # Get feature columns (exclude musicId and frameTime)
    feature_cols = [col for col in pmemo_df.columns if col not in ['musicId', 'frameTime']]
    print(f"[DEBUG] Feature columns: {feature_cols}")
    
    for idx, song_id in enumerate(song_ids):
        try:
            # Get all frames for this song
            song_data = pmemo_df[pmemo_df['musicId'] == song_id]
            
            if song_data.empty:
                failed += 1
                if (idx + 1) % 100 == 0:
                    print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed}")
                continue
            
            # Create features DataFrame from song frames
            fused = song_data[feature_cols].reset_index(drop=True)
            fused['Song_ID'] = song_id
            
            # Create target
            if song_id in arousal_vals and song_id in valence_vals:
                target_row = pd.DataFrame({
                    'Song_ID': [song_id],
                    'Arousal': [arousal_vals[song_id]],
                    'Valence': [valence_vals[song_id]],
                })
            else:
                target_row = pd.DataFrame({
                    'Song_ID': [song_id],
                    'Arousal': [0.0],
                    'Valence': [0.0],
                })
            
            fused_dfs.append(fused)
            target_dfs.append(target_row)
            extracted += 1
            
            if (idx + 1) % 100 == 0:
                print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed}")
        
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"[ERR] Song {song_id}: {type(e).__name__}: {str(e)[:100]}")
            if (idx + 1) % 100 == 0:
                print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed}")
    
    # Combine all songs
    if not fused_dfs:
        print(f"[ERR] No songs successfully extracted for pmemo")
        return None, None, {
            "extracted": 0,
            "failed": failed,
            "total": total_songs,
            "success_pct": 0.0,
        }
    
    fused_df = pd.concat(fused_dfs, ignore_index=True)
    target_df = pd.concat(target_dfs, ignore_index=True).drop_duplicates(subset=['Song_ID'])
    
    # Save fused features
    fused_csv = out_dir / "pmemo_fused_features.csv"
    fused_df.to_csv(fused_csv, index=False)
    print(f"[OK] Saved fused features: {fused_csv}")
    
    # Save target labels
    target_csv = out_dir / "pmemo_target.csv"
    target_df.to_csv(target_csv, index=False)
    print(f"[OK] Saved target labels: {target_csv}")
    
    # Compute stats
    extraction_stats = {
        "extracted": extracted,
        "failed": failed,
        "total": total_songs,
        "success_pct": (100.0 * extracted / total_songs) if total_songs else 0.0,
        "fused_features": stats(fused_df),
    }
    
    return fused_df, target_df, extraction_stats


def process_dataset(
    dataset_name: str,
    song_ids: list,
    audio_dir: Path,
    features_dir: Path,
    arousal_vals: dict,
    valence_vals: dict,
    out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Process all songs in a dataset. Returns (fused_df, target_df, stats_dict)."""
    fused_dfs = []
    target_dfs = []
    extraction_stats = {}
    
    total_songs = len(song_ids)
    extracted = 0
    failed = 0
    missing_audio = 0
    
    print(f"\n[*] Processing {dataset_name}: {total_songs} songs")
    print(f"[DEBUG] Audio dir: {audio_dir}")
    print(f"[DEBUG] Features dir: {features_dir}")
    
    for idx, song_id in enumerate(song_ids):
        audio_file = audio_dir / f"{song_id}.mp3"
        if not audio_file.exists():
            wav_candidate = audio_dir / f"{song_id}.wav"
            if wav_candidate.exists():
                audio_file = wav_candidate
        
        # Skip if audio missing
        if not audio_file.exists():
            missing_audio += 1
            failed += 1
            if (idx + 1) % 100 == 0:
                print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed} (missing: {missing_audio})")
            continue
        
        try:
            # Extract acoustic features
            mert_df, opensmile_df, mfcc_df, mlen = extract_acoustic_features(
                str(audio_file), song_id, str(features_dir)
            )
            
            if mlen <= 0:
                failed += 1
                if (idx + 1) % 100 == 0:
                    print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed} (missing: {missing_audio})")
                continue
            
            # Extract symbolic features
            symbolic_df = extract_symbolic_features(str(audio_file), mlen)
            
            # Combine acoustic features
            acoustic_dfs = [df for df in [mert_df, opensmile_df, mfcc_df] if df is not None]
            if not acoustic_dfs:
                failed += 1
                if (idx + 1) % 100 == 0:
                    print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed} (missing: {missing_audio})")
                continue
            
            acoustic_combined = pd.concat(acoustic_dfs, axis=1)
            
            # Fuse all features
            fused = pd.concat([acoustic_combined, symbolic_df], axis=1)
            fused['Song_ID'] = song_id
            
            # Create target frame matching fused length
            if song_id in arousal_vals and song_id in valence_vals:
                target_row = pd.DataFrame({
                    'Song_ID': [song_id],
                    'Arousal': [arousal_vals[song_id]],
                    'Valence': [valence_vals[song_id]],
                })
            else:
                target_row = pd.DataFrame({
                    'Song_ID': [song_id],
                    'Arousal': [0.0],
                    'Valence': [0.0],
                })
            
            fused_dfs.append(fused)
            target_dfs.append(target_row)
            extracted += 1
            
            if (idx + 1) % 100 == 0:
                print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed} (missing: {missing_audio})")
        
        except Exception as e:
            failed += 1
            if failed <= 5:  # Log first 5 failures
                print(f"[ERR] Song {song_id}: {type(e).__name__}: {str(e)[:100]}")
            if (idx + 1) % 100 == 0:
                print(f"  [{idx + 1}/{total_songs}] Extracted {extracted}, Failed {failed} (missing: {missing_audio})")
    
    # Combine all songs
    if not fused_dfs:
        print(f"[ERR] No songs successfully extracted for {dataset_name}")
        return None, None, {
            "extracted": 0,
            "failed": failed,
            "total": total_songs,
            "missing_audio": missing_audio,
            "success_pct": 0.0,
        }
    
    fused_df = pd.concat(fused_dfs, ignore_index=True)
    target_df = pd.concat(target_dfs, ignore_index=True).drop_duplicates(subset=['Song_ID'])
    
    # Save fused features
    fused_csv = out_dir / f"{dataset_name}_fused_features.csv"
    fused_df.to_csv(fused_csv, index=False)
    print(f"[OK] Saved fused features: {fused_csv}")
    
    # Save target labels
    target_csv = out_dir / f"{dataset_name}_target.csv"
    target_df.to_csv(target_csv, index=False)
    print(f"[OK] Saved target labels: {target_csv}")
    
    # Compute stats
    extraction_stats = {
        "extracted": extracted,
        "failed": failed,
        "total": total_songs,
        "missing_audio": missing_audio,
        "success_pct": (100.0 * extracted / total_songs) if total_songs else 0.0,
        "fused_features": stats(fused_df),
    }
    
    return fused_df, target_df, extraction_stats


def main() -> None:
    workspace = Path(__file__).resolve().parent

    # Create output directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = workspace / "pipeline_results" / f"full_extraction_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Full Dataset Feature Extraction")
    print(f"[*] Output directory: {out_dir}")

    # Load DEAM dataset
    print(f"\n[STEP 1] Loading DEAM annotations...")
    print(f"[SKIP] Skipping DEAM (already extracted)")
    deam_fused = None
    deam_target = None
    deam_stats = {"extracted": 0, "failed": 0, "total": 0}
    deam_song_ids = []
    print(f"\n[STEP 2] Loading PMEmo annotations...")
    try:
        pmemo_df = load_pmemo2019_annotations(pmemo_root="PMEmo2019")
        print(f"[DEBUG] PMEmo columns: {pmemo_df.columns.tolist()}")
        print(f"[DEBUG] PMEmo shape: {pmemo_df.shape}")
        
        # PMEmo has frame-level annotations, aggregate to song level
        pmemo_song_ids = []
        pmemo_arousal = {}
        pmemo_valence = {}
        
        # Check for musicId column
        if 'musicId' in pmemo_df.columns:
            print(f"[OK] Found musicId column in PMEmo")
            
            # Group by musicId and aggregate frame-level labels
            arousal_col = None
            valence_col = None
            
            # Find arousal column
            for col in pmemo_df.columns:
                if 'arousal' in col.lower():
                    arousal_col = col
                    break
            
            # Find valence column
            for col in pmemo_df.columns:
                if 'valence' in col.lower():
                    valence_col = col
                    break
            
            if arousal_col and valence_col:
                # Aggregate frame-level to song-level by mean
                grouped = pmemo_df.groupby('musicId')[[arousal_col, valence_col]].mean()
                pmemo_song_ids = grouped.index.tolist()
                pmemo_arousal = grouped[arousal_col].to_dict()
                pmemo_valence = grouped[valence_col].to_dict()
                print(f"[OK] Found {len(pmemo_song_ids)} unique PMEmo songs (aggregated from frame-level)")
            else:
                print(f"[WARN] Could not find arousal/valence columns in PMEmo")
                pmemo_song_ids = []
        else:
            print(f"[WARN] Could not find musicId column in PMEmo - skipping PMEmo extraction")
            pmemo_song_ids = []
    except Exception as e:
        print(f"[WARN] Could not load PMEmo: {e}")
        import traceback
        traceback.print_exc()
        pmemo_song_ids = []
        pmemo_arousal = {}
        pmemo_valence = {}

    # Process DEAM
    print(f"\n[STEP 3] Processing DEAM (skipped - already extracted)")
    
    # Process PMEmo only
    if pmemo_song_ids:
        pmemo_audio_dir = workspace / "PMEmo2019" / "PMEmo2019" / "chorus"
        pmemo_features_dir = workspace / "PMEmo2019" / "PMEmo2019" / "features" / "features"
        if not pmemo_features_dir.exists():
            pmemo_features_dir = workspace / "PMEmo2019" / "PMEmo2019" / "features"

        pmemo_fused, pmemo_target, pmemo_stats = process_dataset(
            "pmemo",
            pmemo_song_ids,
            pmemo_audio_dir,
            pmemo_features_dir,
            pmemo_arousal,
            pmemo_valence,
            out_dir
        )
    else:
        pmemo_fused = None
        pmemo_target = None
        pmemo_stats = {"extracted": 0, "failed": 0, "total": 0}

    # Save combined dataset (if both available)
    summary = {
        "timestamp": ts,
        "pmemo": pmemo_stats,
    }

    if pmemo_fused is not None:
        print(f"\n[STEP 4] Saving PMEmo only dataset...")
        pmemo_fused_csv = out_dir / "pmemo_fused_features.csv"
        pmemo_fused.to_csv(pmemo_fused_csv, index=False)
        print(f"[OK] Saved PMEmo fused features: {pmemo_fused_csv}")
        
        pmemo_target_csv = out_dir / "pmemo_target.csv"
        pmemo_target.to_csv(pmemo_target_csv, index=False)
        print(f"[OK] Saved PMEmo target labels: {pmemo_target_csv}")
        
        summary["pmemo_features"] = {
            "fused_features": stats(pmemo_fused),
            "target_labels": stats(pmemo_target.select_dtypes(include=[np.number])),
        }

    # Save summary
    summary_path = out_dir / "extraction_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n[OK] Extraction complete!")
    print(f"[OK] Summary saved: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
