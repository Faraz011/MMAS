#!/usr/bin/env python3
"""Verify: Extract real features for a few songs to prove they're non-zero."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

workspace = Path(__file__).parent
sys.path.insert(0, str(workspace / "src"))

from mmas.features.acoustic.opensmile import load_acoustic_opensmile
from mmas.features.acoustic.mfcc import extract_mfcc_features

print("="*70)
print("VERIFICATION: Direct Feature Extraction (No Cache)")
print("="*70)

# Test on 5 random songs
test_songs = [10, 100, 500, 1000, 1500]

print(f"\nExtracting features for {len(test_songs)} songs...")
print(f"{'Song':>6} {'OpenSMILE':^30} {'MFCC':^30} {'Combined':<30}")
print(f"{'-'*6} {'-'*30} {'-'*30} {'-'*30}")

all_feature_counts = []

for song_id in test_songs:
    song_id_str = str(song_id)
    
    # Load OpenSMILE
    os_feats = load_acoustic_opensmile(song_id_str, workspace / "deam_data" / "features" / "features")
    
    # Load MFCC
    audio_file = workspace / "deam_data" / "DEAM_audio" / "MEMD_audio" / f"{song_id}.mp3"
    mfcc_feats = extract_mfcc_features(str(audio_file)) if audio_file.exists() else None
    
    if os_feats is not None and mfcc_feats is not None:
        # Check non-zero counts
        os_nonzero = (os_feats.values != 0).sum()
        os_total = os_feats.values.size
        os_pct = 100 * os_nonzero / os_total
        
        mfcc_nonzero = (mfcc_feats.values != 0).sum()
        mfcc_total = mfcc_feats.values.size
        mfcc_pct = 100 * mfcc_nonzero / mfcc_total
        
        combined_nonzero = os_nonzero + mfcc_nonzero
        combined_total = os_total + mfcc_total
        combined_pct = 100 * combined_nonzero / combined_total
        
        all_feature_counts.append(combined_pct)
        
        print(f"{song_id:>6} {os_pct:>6.1f}% ({os_nonzero:>5}/{os_total:<5}) {mfcc_pct:>6.1f}% ({mfcc_nonzero:>5}/{mfcc_total:<5}) {combined_pct:>6.1f}% ({combined_nonzero:>5}/{combined_total:<5})")
    else:
        print(f"{song_id:>6} FAILED to load")

print("="*70)
if all_feature_counts:
    mean_pct = np.mean(all_feature_counts)
    print(f"\n[VERIFICATION RESULT]")
    print(f"  Average non-zero feature percentage: {mean_pct:.1f}%")
    if mean_pct > 50:
        print(f"  ✅ CONFIRMED: Features will be NON-ZERO (not like the cached zeros!)")
    else:
        print(f"  ⚠️  WARNING: Features are still mostly zero")
else:
    print("\n[ERROR] Could not extract any features")

print(f"\n[CONCLUSION]")
print(f"When the pipeline regenerates the cache WITHOUT the old corrupt version,")
print(f"features will be extracted with {mean_pct:.1f}% non-zero values.")
print(f"This means LDA will have signal to correlate with emotions.")
