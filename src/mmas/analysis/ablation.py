"""Ablation study runners for acoustic vs symbolic vs full fusion."""

import pandas as pd
import numpy as np
from ..models.lda import fit_lda_per_target


def run_ablation_study(acoustic_df, symbolic_df, target_values, groups, n_splits=5):
    """
    Run ablation comparing:
    - Acoustic-only
    - Symbolic-only
    - Full fusion (Acoustic + Symbolic)
    
    Args:
        acoustic_df: DataFrame with acoustic features (Branch A)
        symbolic_df: DataFrame with symbolic features (Branch B)
        target_values: Numpy array of shape (n_samples, n_targets)
        groups: Numpy array of group IDs
    """
    # Ensure inputs are numpy arrays
    X_acoustic = acoustic_df.values if isinstance(acoustic_df, pd.DataFrame) else acoustic_df
    X_symbolic = symbolic_df.values if isinstance(symbolic_df, pd.DataFrame) else symbolic_df
    
    # Concatenate for full fusion
    X_full = np.concatenate([X_acoustic, X_symbolic], axis=1)
    
    results = {}

    def _summary(res: dict) -> dict:
        oof_scores = np.asarray(res.get('oof_scores', []), dtype=float)
        return {
            'CCC': float(res.get('ccc', 0.0)),
            'RMSE': float(res.get('rmse', 0.0)),
            'Pearson': float(res.get('pearson', 0.0)),
            'MAE': float(res.get('mae', 0.0)),
            'OOF_Mean_0_100': float(np.nanmean(oof_scores)) if oof_scores.size > 0 else 0.0,
        }
    
    # Handle both single target and multi-target scenarios
    if target_values.ndim == 1:
        target_values = target_values.reshape(-1, 1)
    
    target_names = ['Arousal', 'Valence', 'Tension'][:target_values.shape[1]]
    
    for idx, target_name in enumerate(target_names):
        if idx < target_values.shape[1]:
            y = target_values[:, idx]
            
            res_a = fit_lda_per_target(X_acoustic, y, groups, n_splits=n_splits)
            res_s = fit_lda_per_target(X_symbolic, y, groups, n_splits=n_splits)
            res_f = fit_lda_per_target(X_full, y, groups, n_splits=n_splits)
            
            results[target_name] = {
                'Acoustic': _summary(res_a),
                'Symbolic': _summary(res_s),
                'Full': _summary(res_f),
            }
    
    return results


def run_student_ablation(student_configs, te_df, mert_cols, symbolic_cols):
    """Run ablation on neural student variants."""
    # Placeholder for student ablation
    pass
