#!/usr/bin/env python3
"""Test MERT feature extraction on a single audio file."""

from pathlib import Path
import sys

workspace = Path(__file__).parent
sys.path.insert(0, str(workspace / "src"))

from mmas.features.acoustic.mert import load_acoustic_mert

test_audio = workspace / "deam_data" / "DEAM_audio" / "MEMD_audio" / "10.mp3"

print(f"Testing MERT extraction on: {test_audio}")
print(f"Audio file exists: {test_audio.exists()}")

if test_audio.exists():
    print(f"\nAttempting to extract MERT features...")
    try:
        features_df = load_acoustic_mert(str(test_audio))
        if features_df is None:
            print("[!] RETURNED None")
        else:
            print(f"[OK] Shape: {features_df.shape}")
            print(f"[OK] Columns: {features_df.columns.tolist()}")
            print(f"[OK] Sample values:\n{features_df.head()}")
            print(f"[OK] Feature stats:")
            print(f"     Mean: {features_df.values.mean():.6f}")
            print(f"     Std: {features_df.values.std():.6f}")
            print(f"     Min: {features_df.values.min():.6f}")
            print(f"     Max: {features_df.values.max():.6f}")
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"[!] Audio file not found!")
