"""Performance metrics: Pearson r, CCC, RMSE."""

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error


def pearsonr_safe(y_true, y_pred):
    """Pearson r with edge case handling."""
    if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return np.nan
    return float(pearsonr(y_true, y_pred)[0])


def spearmanr_safe(y_true, y_pred):
    """Spearman rho with edge case handling."""
    if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return np.nan
    return float(spearmanr(y_true, y_pred)[0])


def ccc(y_true, y_pred):
    """Lin's Concordance Correlation Coefficient."""
    mu_t = np.mean(y_true)
    mu_p = np.mean(y_pred)
    var_t = np.var(y_true)
    var_p = np.var(y_pred)
    cov = np.mean((y_true - mu_t) * (y_pred - mu_p))
    return (2 * cov) / (var_t + var_p + (mu_t - mu_p)**2 + 1e-8)


def rmse(y_true, y_pred):
    """Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))
