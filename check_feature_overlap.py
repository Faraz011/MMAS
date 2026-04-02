import pandas as pd
import json
from pathlib import Path

folder = Path('pipeline_results/feature_probe_20260331_112346')

print("=== FEATURE COLUMN ANALYSIS ===\n")

csv_files = {
    'mert_song_2.csv': 'MERT (Acoustic)',
    'opensmile_song_2.csv': 'OpenSMILE (Acoustic)',
    'mfcc_song_2.csv': 'MFCC (Acoustic)',
    'symbolic_song_2.csv': 'Symbolic'
}

all_columns = {}
total_cols = 0
feature_summary = {}

for file, label in csv_files.items():
    path = folder / file
    if not path.exists():
        print(f"[SKIP] {file} not found")
        continue
    
    df = pd.read_csv(path)
    cols = list(df.columns)
    total_cols += len(cols)
    
    print(f"\n[{label}]")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"  Columns ({len(cols)}): {cols[:5]}{'...' if len(cols) > 5 else ''}")
    print(f"  Data types: {df.dtypes.value_counts().to_dict()}")
    print(f"  Stats: min={df.values.min():.4f}, max={df.values.max():.4f}, mean={df.values.mean():.4f}")
    
    feature_summary[file] = {
        'rows': df.shape[0],
        'cols': df.shape[1],
        'col_names': cols,
        'min': float(df.values.min()),
        'max': float(df.values.max()),
        'mean': float(df.values.mean()),
    }
    
    # Check for overlaps
    for col in cols:
        if col in all_columns:
            print(f"  [WARN] DUPLICATE: {col} (also in {all_columns[col]})")
        else:
            all_columns[col] = label

print("\n" + "="*60)
print("=== OVERLAP CHECK ===")
unique_cols = len(all_columns)
duplicate_count = total_cols - unique_cols

print(f"Total columns: {total_cols}")
print(f"Unique columns: {unique_cols}")

if duplicate_count == 0:
    print("✓ [OK] NO OVERLAPPING - All columns are unique!\n")
else:
    print(f"✗ [ERR] {duplicate_count} duplicate columns found!\n")

# Save summary
with open('feature_analysis.json', 'w') as f:
    json.dump(feature_summary, f, indent=2)

print("Summary saved to feature_analysis.json")
