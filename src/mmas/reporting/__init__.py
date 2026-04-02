"""Report generation and visualization."""

from .text_report import generate_audio_report
from .html_report import render_report_card
from .visualizations import (
    plot_index_vs_groundtruth,
    plot_feature_weights,
    plot_ablation_comparison,
    build_radar_chart_base64,
    build_waveform_overlay_base64,
)

__all__ = [
    'generate_audio_report',
    'render_report_card',
    'plot_index_vs_groundtruth',
    'plot_feature_weights',
    'plot_ablation_comparison',
    'build_radar_chart_base64',
    'build_waveform_overlay_base64',
]
