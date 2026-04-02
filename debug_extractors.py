#!/usr/bin/env python
"""Debug feature extractors to see what's being returned."""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# Load cache to see what was actually processed
cache_file = Path('mmas_full_dataset_cache.pkl')
if not cache_file.exists():
    print("Cache file not found!")
    exit(1)

with open(cache_file, 'rb') as f:
    cache = pickle.load(f)

fused_df = cache['fused_df']
print("=" * 80)
print("CACHE ANALYSIS")
print("=" * 80)
print(f"Shape: {fused_df.shape}")
print(f"Columns: {list(fused_df.columns)[:15]}...")
print(f"All zeros: {(fused_df == 0).all().all()}")
print(f"Non-zero elements: {np.count_nonzero(fused_df.values)}")

# Check each feature type
print("\n" + "=" * 80)
print("FEATURE BREAKDOWN BY TYPE")
print("=" * 80)

col_types = {
    'MERT': [c for c in fused_df.columns if c.startswith('MERT')],
    'OpenSMILE': [c for c in fused_df.columns if c.startswith('Acoustic_OS')],
    'MFCC': [c for c in fused_df.columns if c.startswith('Acoustic_MFCC')],
    'Symbolic': [c for c in fused_df.columns if c.startswith('Symbolic')],
}

for ftype, cols in col_types.items():
    if cols:
        subset = fused_df[cols]
        non_zero = np.count_nonzero(subset.values)
        total = subset.shape[0] * subset.shape[1]
        print(f"{ftype:15} ({len(cols):2} cols): {non_zero:8,} / {total:8,} non-zero ({100*non_zero/total:6.2f}%)")
        # Check if all NaN before fillna
        print(f"  - Rows with all zeros: {(subset == 0).all(axis=1).sum()}")
        print(f"  - Min non-zero value: {subset[subset > 0].min().min() if (subset > 0).any().any() else 'N/A'}")

# Check samples
print("\n" + "=" * 80)
print("SAMPLE DATA")
print("=" * 80)
for i in [0, 100, 500, 1000]:
    if i < len(fused_df):
        row = fused_df.iloc[i]
        print(f"Row {i}: {row[:5].values} ... {row[-2:].values}")
