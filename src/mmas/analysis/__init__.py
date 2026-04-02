"""Analysis and evaluation modules."""

from .validation import train_baseline_svm
from .metrics import pearsonr_safe, spearmanr_safe, ccc, rmse
from .ablation import run_ablation_study, run_student_ablation
from .lda_analysis import extract_lda_weights, plot_feature_weights

__all__ = [
    'train_baseline_svm',
    'pearsonr_safe',
    'spearmanr_safe',
    'ccc',
    'rmse',
    'run_ablation_study',
    'run_student_ablation',
    'extract_lda_weights',
    'plot_feature_weights',
]
