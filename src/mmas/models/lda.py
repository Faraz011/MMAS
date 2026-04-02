"""LDA-based emotion analysis (linear baseline)."""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import KFold


def _ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    denom = var_true + var_pred + (mean_true - mean_pred) ** 2
    if denom <= 1e-12:
        return 0.0
    return float(2 * cov / denom)


def fit_lda_per_target(
    X: np.ndarray,
    y_continuous: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """
    Fit LDA via GroupKFold cross-validation.
    
    Maps continuous emotion score to binary classification, then extracts
    the LDA projection as a scalar index (0-100).
    
    Args:
        X: Feature matrix [n_samples, n_features].
        y_continuous: Continuous target values.
        groups: Group IDs (song_id) for GroupKFold.
        n_splits: Number of CV folds.
        
    Returns:
        dict with 'oof_scores', 'weights', 'scaler'.
    """
    # Remove NaN values
    valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y_continuous) | np.isnan(groups))
    X = X[valid_mask]
    y_continuous = y_continuous[valid_mask]
    groups = groups[valid_mask]
    
    if len(X) == 0:
        # Return dummy result if no valid samples
        return {
            'oof_scores': np.array([]),
            'weights': np.zeros(X.shape[1] if X.ndim > 1 else 1),
            'scaler': StandardScaler(),
            'score_range': (0, 1),
        }
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Normalize y_continuous to [0, 1] for direct regression
    y_min, y_max = np.nanmin(y_continuous), np.nanmax(y_continuous)
    y_norm = (y_continuous - y_min) / (y_max - y_min + 1e-8)
    oof_scores = np.zeros(len(X_scaled))
    
    # Check if we have enough unique groups for CV
    n_unique_groups = len(np.unique(groups))
    effective_n_splits = min(n_splits, n_unique_groups)
    
    if effective_n_splits < 2:
        # Not enough groups for GroupKFold: use Ridge Regression for continuous prediction
        from sklearn.linear_model import Ridge
        n_samples = len(X_scaled)
        k_splits = min(5, max(2, n_samples // 20))
        if k_splits >= 2:
            kf = KFold(n_splits=k_splits, shuffle=True, random_state=42)
            for train_idx, test_idx in kf.split(X_scaled):
                X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
                y_tr = y_norm[train_idx]
                ridge = Ridge(alpha=0.01)  # Reduce regularization to allow learning
                ridge.fit(X_tr, y_tr)
                oof_scores[test_idx] = ridge.predict(X_te)
        else:
            from sklearn.linear_model import Ridge
            ridge = Ridge(alpha=0.01)  # Reduce regularization
            ridge.fit(X_scaled, y_norm)
            oof_scores = ridge.predict(X_scaled)
    else:
        from sklearn.linear_model import Ridge
        gkf = GroupKFold(n_splits=effective_n_splits)
        for train_idx, test_idx in gkf.split(X_scaled, y_norm, groups):
            X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
            y_tr = y_norm[train_idx]
            
            ridge = Ridge(alpha=0.01)  # Reduce regularization to allow learning
            ridge.fit(X_tr, y_tr)
            oof_scores[test_idx] = ridge.predict(X_te)
    
    # oof_scores now contains continuous predictions in [0, 1]
    # Clip to valid range
    oof_scores = np.clip(oof_scores, 0.0, 1.0)
    
    # Metrics in [0, 1] space
    lda_norm = oof_scores
    y_norm_target = y_norm

    pearson = float(np.corrcoef(y_norm_target, lda_norm)[0, 1]) if len(y_norm_target) > 1 else 0.0
    rmse = float(np.sqrt(np.mean((y_norm_target - lda_norm) ** 2)))
    mae = float(np.mean(np.abs(y_norm_target - lda_norm)))
    ccc = _ccc(y_norm_target, lda_norm)

    # Refit on full data to get final weights
    from sklearn.linear_model import Ridge
    ridge_full = Ridge(alpha=0.01)  # Reduce regularization to allow learning
    ridge_full.fit(X_scaled, y_norm)
    
    return {
        'oof_scores': oof_scores * 100.0,  # Return as 0-100 for consistency
        'weights': ridge_full.coef_,
        'scaler': scaler,
        'score_range': (y_min, y_max),
        'ccc': ccc,
        'pearson': pearson,
        'rmse': rmse,
        'mae': mae,
    }
