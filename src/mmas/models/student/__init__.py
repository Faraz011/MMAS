"""Student neural network architectures and training."""

from .tcn import BranchTCN, TCNCrossAttentionStudent, AcousticOnlyTCNStudent, ConcatTCNStudent
from .distillation import train_student_with_kd, predict_student_bundle

__all__ = [
    'BranchTCN',
    'TCNCrossAttentionStudent',
    'AcousticOnlyTCNStudent',
    'ConcatTCNStudent',
    'train_student_with_kd',
    'predict_student_bundle',
]
