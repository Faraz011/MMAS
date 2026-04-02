#!/usr/bin/env python3
"""Debug OpenSMILE loading directly."""

from pathlib import Path
import sys

workspace = Path(__file__).parent
sys.path.insert(0, str(workspace / "src"))

# Test with correct import
from mmas.features.acoustic.opensmile import load_acoustic_opensmile

test_song_id = "10"
features_dir = workspace / "deam_data" / "features" / "features"

print(f"Loading OpenSMILE for song {test_song_id}")
print(f"Features dir: {features_dir}")
print(f"Dir exists: {features_dir.exists()}")

feature_file = features_dir / f"{test_song_id}.csv"
print(f"Feature file: {feature_file}")
print(f"File exists: {feature_file.exists()}")

try:
    result = load_acoustic_opensmile(test_song_id, features_dir)
    if result is None:
        print("[!] Returned None")
    else:
        print(f"[OK] Shape: {result.shape}")
        print(f"[OK] Columns: {result.columns.tolist()[:5]}")
        arr = result.values
        print(f"[OK] Non-zero values: {(arr != 0).sum()} / {arr.size}")
        print(f"[OK] Mean values:\n{result.mean()}")
except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
