#!/usr/bin/env python3
"""Verify the regenerated cache has real features (not zeros)."""

from pathlib import Path
import pickle
import numpy as np

workspace = Path(__file__).parent
cache_file = workspace / "mmas_full_dataset_cache.pkl"

print(f"Loading regenerated cache: {cache_file}")
print(f"File size: {cache_file.stat().st_size / 1024 / 1024:.2f} MB")
print("="*70)

try:
    with open(cache_file, "rb") as f:
        cache_data = pickle.load(f)
    
    fused_df = cache_data['fused_df']
    target_df = cache_data['target_df']
    
    print(f"\n[CACHE CONTENTS]")
    print(f"  Fused features shape:   {fused_df.shape}")
    print(f"  Target shape:           {target_df.shape}")
    print(f"  Feature columns:        {fused_df.columns.tolist()[:8]}...")
    
    # Check for zeros
    X = fused_df.values.astype(np.float32)
    nonzero_count = (X != 0).sum()
    total_count = X.size
    nonzero_pct = 100 * nonzero_count / total_count
    
    print(f"\n[FEATURE QUALITY CHECK]")
    print(f"  Total elements:         {total_count:,.0f}")
    print(f"  Non-zero elements:      {nonzero_count:,.0f}")
    print(f"  Non-zero percentage:    {nonzero_pct:.1f}%")
    
    # Compare to old corrupted cache (which was 0%)
    print(f"\n[COMPARISON]")
    print(f"  Old cache (corrupted):  0% non-zero ❌")
    print(f"  New cache (regenerated):{nonzero_pct:.1f}% non-zero ✅")
    
    if nonzero_pct > 50:
        print(f"\n  ✅ SUCCESS! New cache has real features!")
        print(f"     LDA will now have signal to correlate with emotions.")
    else:
        print(f"\n  ⚠️  WARNING: New cache still mostly zeros!")
    
    # Feature statistics
    print(f"\n[FEATURE STATISTICS]")
    feature_means = np.mean(X, axis=0)
    feature_stds = np.std(X, axis=0)
    print(f"  Feature means:          Min={feature_means.min():.6f}, Max={feature_means.max():.6f}")
    print(f"  Feature stds:           Min={feature_stds.min():.6f}, Max={feature_stds.max():.6f}")
    
    # Target statistics
    print(f"\n[TARGET STATISTICS]")
    arousal = target_df['Arousal'].values
    valence = target_df['Valence'].values
    print(f"  Arousal:                Mean={arousal.mean():.4f}, Std={arousal.std():.4f}")
    print(f"  Valence:                Mean={valence.mean():.4f}, Std={valence.std():.4f}")
    
except Exception as e:
    print(f"[ERROR] Failed to load cache: {e}")
    import traceback
    traceback.print_exc()
