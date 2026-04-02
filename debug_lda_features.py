#!/usr/bin/env python3
"""Debug: Analyze LDA feature matrix and targets."""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import pickle

workspace = Path(__file__).parent
cache_file = workspace / "mmas_full_dataset_cache.pkl"

# Load cached data
if cache_file.exists():
    print(f"[*] Loading cached data from {cache_file}...")
    with open(cache_file, "rb") as f:
        cache_data = pickle.load(f)
        fused_df = cache_data['fused_df']
        target_df = cache_data['target_df']
else:
    print(f"[!] Cache file not found: {cache_file}")
    sys.exit(1)

# Fill NaNs
fused_df = fused_df.fillna(0)
target_df = target_df.fillna(0)

X = fused_df.values.astype(np.float32)
y_arousal = target_df['Arousal'].values
y_valence = target_df['Valence'].values
groups = target_df['Song_ID'].values

print(f"\n{'='*70}")
print(f"FEATURE MATRIX DIAGNOSTICS")
print(f"{'='*70}")
print(f"Shape:                {X.shape}")
print(f"Feature columns:      {len(fused_df.columns)} ({', '.join(fused_df.columns[:5].tolist())}...)")
print(f"Data type:            {X.dtype}")

# Feature statistics
print(f"\n{'='*70}")
print(f"FEATURE STATISTICS (across all {X.shape[0]} samples)")
print(f"{'='*70}")

feature_means = np.mean(X, axis=0)
feature_stds = np.std(X, axis=0)
feature_mins = np.min(X, axis=0)
feature_maxs = np.max(X, axis=0)
feature_zero_counts = np.sum(X == 0, axis=0)
feature_zero_pcts = 100 * feature_zero_counts / X.shape[0]

print(f"Feature means:        Min={feature_means.min():.6f}, Max={feature_means.max():.6f}, Mean={feature_means.mean():.6f}")
print(f"Feature stds:         Min={feature_stds.min():.6f}, Max={feature_stds.max():.6f}, Mean={feature_stds.mean():.6f}")
print(f"Feature ranges:       Min={feature_mins.min():.6f}, Max={feature_maxs.max():.6f}")
print(f"Zero-filled features: {np.sum(feature_zero_pcts == 100)} out of {X.shape[1]} features are 100% zeros")
print(f"Mostly zero (>99%):   {np.sum(feature_zero_pcts > 99)} features")
print(f"Mostly zero (>50%):   {np.sum(feature_zero_pcts > 50)} features")

# Show worst features
worst_idx = np.argsort(feature_zero_pcts)[::-1][:5]
print(f"\nWorst 5 features (most zeros):")
for idx in worst_idx:
    print(f"  {fused_df.columns[idx]:30s}: {feature_zero_pcts[idx]:.1f}% zeros, mean={feature_means[idx]:.6f}, std={feature_stds[idx]:.6f}")

# Show best features
best_idx = np.argsort(feature_zero_pcts)[:5]
print(f"\nBest 5 features (fewest zeros):")
for idx in best_idx:
    print(f"  {fused_df.columns[idx]:30s}: {feature_zero_pcts[idx]:.1f}% zeros, mean={feature_means[idx]:.6f}, std={feature_stds[idx]:.6f}")

# Target statistics
print(f"\n{'='*70}")
print(f"TARGET STATISTICS")
print(f"{'='*70}")
print(f"Arousal:              Min={y_arousal.min():.4f}, Max={y_arousal.max():.4f}, Mean={y_arousal.mean():.4f}, Std={y_arousal.std():.4f}")
print(f"Valence:              Min={y_valence.min():.4f}, Max={y_valence.max():.4f}, Mean={y_valence.mean():.4f}, Std={y_valence.std():.4f}")
print(f"Unique groups:        {len(np.unique(groups))}")

# Correlation analysis
print(f"\n{'='*70}")
print(f"FEATURE-TARGET CORRELATIONS (Pearson)")
print(f"{'='*70}")

from scipy.stats import pearsonr

correlations_arousal = []
correlations_valence = []
for i in range(X.shape[1]):
    if feature_stds[i] > 1e-6:  # Only non-zero variance features
        try:
            r, p = pearsonr(X[:, i], y_arousal)
            correlations_arousal.append((fused_df.columns[i], r, p))
        except:
            pass
        try:
            r, p = pearsonr(X[:, i], y_valence)
            correlations_valence.append((fused_df.columns[i], r, p))
        except:
            pass

if correlations_arousal:
    correlations_arousal.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f"\nTop 10 features correlated with Arousal:")
    for feat, r, p in correlations_arousal[:10]:
        print(f"  {feat:30s}: r={r:+.4f}, p={p:.2e}")
    
    print(f"\nBottom 10 features (least correlated with Arousal):")
    for feat, r, p in correlations_arousal[-10:]:
        print(f"  {feat:30s}: r={r:+.4f}, p={p:.2e}")
else:
    print(f"  WARNING: No features with non-zero variance!")

print(f"\nMean absolute correlation with Arousal: {np.mean([abs(c[1]) for c in correlations_arousal]):.4f}")
print(f"Mean absolute correlation with Valence: {np.mean([abs(c[1]) for c in correlations_valence]):.4f}")

# Group statistics
print(f"\n{'='*70}")
print(f"GROUP (SONG) STATISTICS")
print(f"{'='*70}")
for group_id in np.unique(groups)[:5]:
    mask = groups == group_id
    print(f"Song {group_id:4d}: {np.sum(mask):6d} samples, Arousal=[{y_arousal[mask].min():.2f}, {y_arousal[mask].max():.2f}]")
print(f"  ... ({len(np.unique(groups)) - 5} more groups)")

print(f"\n[!] DIAGNOSIS:")
print(f"  - Are features mostly zeros? {np.sum(feature_zero_pcts > 95)} / {X.shape[1]} features > 95% zero")
print(f"  - Do features vary? Mean std={feature_stds.mean():.6f} (should be > 0.1)")
print(f"  - Do targets vary? Arousal std={y_arousal.std():.4f} (should be > 0.1)")
print(f"  - Are features correlated? Max |r|={max([abs(c[1]) for c in correlations_arousal], default=0):.4f} (should be > 0.3 for good features)")
