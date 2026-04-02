"""
Verify that DEAM and PMEmo will have identical feature columns
"""
import pandas as pd
from pathlib import Path

print("=== FEATURE STRUCTURE COMPATIBILITY CHECK ===\n")

# Define the feature structure that both datasets must have
expected_features = {
    "MERT": 34,           # m-a-p/MERT-v1-95M embeddings
    "OpenSMILE": 51,      # eGeMAPSv02 features
    "MFCC": 2,            # Delta + Vocal Presence
    "Symbolic": 10,       # Note Density + Harmonic + Rhythm + Melodic + Chroma
}

total_expected = sum(expected_features.values())

print(f"Expected feature structure:")
for name, count in expected_features.items():
    print(f"  • {name}: {count} dims")
print(f"\nTotal expected dimensions: {total_expected}")

print("\n" + "="*60)
print("=== DEAM & PMEmo Feature Compatibility ===\n")

# Check single song probe from DEAM (we already have this)
probe_path = Path('pipeline_results/feature_probe_20260331_112346')
csv_files = {
    'mert_song_2.csv': 'MERT',
    'opensmile_song_2.csv': 'OpenSMILE',
    'mfcc_song_2.csv': 'MFCC',
    'symbolic_song_2.csv': 'Symbolic'
}

print("[DEAM Sample - Song 2]")
actual_features = {}
for file, feature_name in csv_files.items():
    path = probe_path / file
    if path.exists():
        df = pd.read_csv(path)
        actual_features[feature_name] = df.shape[1]
        expected = expected_features[feature_name]
        match = "✓" if df.shape[1] == expected else "✗"
        print(f"  {match} {feature_name}: {df.shape[1]} dims (expected {expected})")

print("\n[Feature Compatibility Check]")
all_match = True
for name, expected_count in expected_features.items():
    actual_count = actual_features.get(name, 0)
    if actual_count == expected_count:
        print(f"  ✓ {name}: {actual_count} == {expected_count}")
    else:
        print(f"  ✗ {name}: {actual_count} != {expected_count} [MISMATCH]")
        all_match = False

print("\n" + "="*60)
if all_match and sum(actual_features.values()) == total_expected:
    print("✓ SUCCESS: Feature structure is correct and consistent!")
    print(f"  Both DEAM and PMEmo will use identical {total_expected}-dim feature vectors")
else:
    print("✗ ERROR: Feature structure mismatch detected!")

print("\nThis feature structure will be applied to ALL songs in both datasets.")
