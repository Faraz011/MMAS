#!/usr/bin/env python3
"""Test all feature extraction types to find which is failing."""

from pathlib import Path
import sys
import numpy as np

workspace = Path(__file__).parent
sys.path.insert(0, str(workspace / "src"))

test_audio = workspace / "deam_data" / "DEAM_audio" / "MEMD_audio" / "10.mp3"
test_song_id = "10"

print(f"Testing feature extraction on: {test_audio}")
print(f"=" * 70)

# Test 1: OpenSMILE
print("\n[1] Testing OpenSMILE features...")
try:
    from mmas.features.acoustic.opensmile_features import load_acoustic_opensmile
    os_features = load_acoustic_opensmile(test_song_id, workspace / "deam_data")
    if os_features is None:
        print(f"    [!] Returned None")
    else:
        print(f"    [OK] Shape: {os_features.shape}")
        print(f"    [OK] Non-zero values: {(os_features != 0).sum()} / {os_features.size}")
except Exception as e:
    print(f"    [ERROR] {type(e).__name__}: {str(e)[:100]}")

# Test 2: MFCC
print("\n[2] Testing MFCC features...")
try:
    from mmas.features.acoustic.mfcc import extract_mfcc_features
    mfcc_features = extract_mfcc_features(str(test_audio))
    if mfcc_features is None:
        print(f"    [!] Returned None")
    else:
        print(f"    [OK] Shape: {mfcc_features.shape}")
        print(f"    [OK] Non-zero values: {(mfcc_features != 0).sum()} / {mfcc_features.size}")
except Exception as e:
    print(f"    [ERROR] {type(e).__name__}: {str(e)[:100]}")

# Test 3: MERT
print("\n[3] Testing MERT features...")
try:
    from mmas.features.acoustic.mert import load_acoustic_mert
    mert_features = load_acoustic_mert(str(test_audio))
    if mert_features is None:
        print(f"    [!] Returned None (feature loading failed)")
    else:
        print(f"    [OK] Shape: {mert_features.shape}")
        arr = mert_features.values
        print(f"    [OK] Non-zero values: {(arr != 0).sum()} / {arr.size}")
except Exception as e:
    print(f"    [ERROR] {type(e).__name__}: {str(e)[:100]}")

# Test 4: Symbolic (Note Density)
print("\n[4] Testing symbolic features (note density)...")
try:
    from mmas.features.symbolic.note_density import extract_note_density
    note_density = extract_note_density(str(test_audio))
    if note_density is None:
        print(f"    [!] Returned None")
    else:
        print(f"    [OK] Shape: {np.array(note_density).shape}")
        print(f"    [OK] Non-zero values: {(np.array(note_density) != 0).sum()} / {len(note_density)}")
except Exception as e:
    print(f"    [ERROR] {type(e).__name__}: {str(e)[:100]}")

# Test 5: MIDI/Harmony
print("\n[5] Testing MIDI features (harmonic)...")
try:
    from mmas.features.symbolic.midi import get_midi
    from mmas.features.symbolic.harmonic import extract_harmonic_features
    midi_data = get_midi(str(test_audio))
    if midi_data:
        harmonic = extract_harmonic_features(midi_data)
        if harmonic is None:
            print(f"    [!] MIDI found but harmonic features returned None")
        else:
            print(f"    [OK] Shape: {harmonic.shape}")
            arr = harmonic.values if hasattr(harmonic, 'values') else harmonic
            print(f"    [OK] Non-zero values: {(arr != 0).sum()} / {arr.size}")
    else:
        print(f"    [!] No MIDI data found for audio")
except Exception as e:
    print(f"    [ERROR] {type(e).__name__}: {str(e)[:100]}")

print(f"\n{'='*70}")
print("[SUMMARY] One or more feature extractors are failing completely.")
print("This causes features to be filled with zeros, so LDA has no signal.")
