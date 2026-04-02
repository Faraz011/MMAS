"""Visualization functions for charts, plots, and radar diagrams."""

import matplotlib.pyplot as plt
import numpy as np


def plot_index_vs_groundtruth(index_scores, ground_truth, title):
    """Plot MMAS index against ground truth."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(index_scores, label='MMAS Index')
    ax.plot(ground_truth, label='Ground Truth', alpha=0.7)
    ax.set_title(title)
    ax.legend()
    return fig


def plot_feature_weights(weights, feature_names, top_k=15):
    """Bar plot of top LDA/model weights."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_idx = np.argsort(np.abs(weights))[-top_k:]
    ax.barh(np.array(feature_names)[sorted_idx], weights[sorted_idx])
    ax.set_title(f'Top {top_k} Feature Weights')
    return fig


def plot_ablation_comparison(ablation_results, metric: str = 'CCC'):
    """Compare acoustic-only, symbolic-only, full fusion using a chosen metric."""
    targets = list(ablation_results.items())
    n_targets = max(1, len(targets))
    fig, axes = plt.subplots(1, n_targets, figsize=(5 * n_targets, 4))
    if n_targets == 1:
        axes = [axes]

    def _to_scalar(value):
        arr = np.asarray(value)
        if arr.size == 0:
            return 0.0
        return float(np.nanmean(arr.astype(float)))

    def _extract_value(branch_value):
        if isinstance(branch_value, dict):
            if metric in branch_value:
                return float(branch_value[metric])
            for fallback_metric in ('CCC', 'Pearson', 'RMSE', 'MAE', 'OOF_Mean_0_100'):
                if fallback_metric in branch_value:
                    return float(branch_value[fallback_metric])
            return 0.0
        return _to_scalar(branch_value)

    for ax, (target, scores) in zip(axes, targets):
        acoustic = _extract_value(scores.get('Acoustic', 0.0))
        symbolic = _extract_value(scores.get('Symbolic', 0.0))
        full = _extract_value(scores.get('Full', 0.0))
        vals = [acoustic, symbolic, full]
        ax.bar(['Acoustic', 'Symbolic', 'Full'], vals)
        ax.set_title(f'{target}')
        ax.set_ylabel(metric)
        if metric in ('CCC', 'Pearson'):
            ax.set_ylim([-1.0, 1.0])
        else:
            min_v = float(np.min(vals))
            max_v = float(np.max(vals))
            if min_v >= 0:
                ax.set_ylim([0, max(1.0, max_v * 1.2)])
            else:
                span = max_v - min_v
                pad = max(0.1, 0.2 * span)
                ax.set_ylim([min_v - pad, max_v + pad])

    fig.suptitle(f'Ablation Comparison ({metric})')
    fig.tight_layout()
    return fig


def build_radar_chart_base64(arousal, tension, **kwargs):
    """Generate radar chart as base64 image."""
    # Placeholder
    return 'data:image/png;base64,...'


def build_waveform_overlay_base64(song_id, audio_dir):
    """Generate waveform with temporal annotation as base64."""
    # Placeholder
    return 'data:image/png;base64,...'

def plot_lda_vs_tcn_comparison(lda_predictions, tcn_predictions, ground_truth, targets=['Arousal', 'Valence', 'Tension']):
    """
    Compare LDA baseline vs TCN student model predictions with 4-plot diagnostic.
    
    Generates 2x2 subplot grid:
    - Top-left: Model Predictions (time series)
    - Top-right: Prediction Accuracy (scatter plot)
    - Bottom-left: Error Distribution (histogram)
    - Bottom-right: Metrics Comparison (bar chart)
    
    Args:
        lda_predictions: Dict with keys per target containing LDA predictions
        tcn_predictions: Array of TCN predictions (n_samples, 3) for [Arousal, Valence, Tension]
        ground_truth: Array of ground truth values (n_samples, 3)
        targets: List of target names
    
    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Use first target (Arousal) for all comparisons
    idx = 0  # Arousal
    target_name = targets[idx] if idx < len(targets) else 'Arousal'
    
    # Get predictions
    gt = ground_truth[:, idx] if ground_truth.ndim > 1 and ground_truth.shape[1] > idx else ground_truth
    tcn_pred = tcn_predictions[:, idx] if tcn_predictions.ndim > 1 and tcn_predictions.shape[1] > idx else tcn_predictions
    
    lda_pred = None
    if lda_predictions and target_name in lda_predictions:
        lda_pred = np.array(lda_predictions[target_name])
    
    # Ensure consistent lengths
    if lda_pred is not None:
        min_len = min(len(gt), len(tcn_pred), len(lda_pred))
        gt = gt[:min_len]
        tcn_pred = tcn_pred[:min_len]
        lda_pred = lda_pred[:min_len]
    else:
        min_len = min(len(gt), len(tcn_pred))
        gt = gt[:min_len]
        tcn_pred = tcn_pred[:min_len]
    
    # ====== Plot 1: Model Predictions (Time Series) ====
    ax1 = axes[0, 0]
    ax1.plot(gt, linewidth=2.5, label='Ground Truth', color='black', linestyle='-', alpha=0.9)
    if lda_pred is not None:
        ax1.plot(lda_pred, linewidth=2, label='LDA', color='#3498db', alpha=0.7)
    ax1.plot(tcn_pred, linewidth=2, label='TCN+CrossAttn', color='#e74c3c', alpha=0.7)
    ax1.set_title('Model Predictions', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Frame Index')
    ax1.set_ylabel('Predicted Score')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    y_stack = [gt, tcn_pred]
    if lda_pred is not None:
        y_stack.append(lda_pred)
    y_all = np.concatenate(y_stack)
    y_min, y_max = float(np.min(y_all)), float(np.max(y_all))
    y_margin = max(0.05, 0.1 * (y_max - y_min + 1e-8))
    ax1.set_ylim([y_min - y_margin, y_max + y_margin])
    
    # ====== Plot 2: Prediction Accuracy (Scatter) ====
    ax2 = axes[0, 1]
    if lda_pred is not None:
        ax2.scatter(gt, lda_pred, alpha=0.6, s=40, label='LDA', color='#3498db', edgecolors='navy', linewidth=0.5)
    ax2.scatter(gt, tcn_pred, alpha=0.6, s=40, label='TCN', color='#e74c3c', edgecolors='darkred', linewidth=0.5)
    scatter_stack = [gt, tcn_pred]
    if lda_pred is not None:
        scatter_stack.append(lda_pred)
    s_all = np.concatenate(scatter_stack)
    s_min, s_max = float(np.min(s_all)), float(np.max(s_all))
    s_margin = max(0.05, 0.1 * (s_max - s_min + 1e-8))
    lo = s_min - s_margin
    hi = s_max + s_margin
    ax2.plot([lo, hi], [lo, hi], 'k--', linewidth=2, alpha=0.5, label='Perfect')
    ax2.set_title('Prediction Accuracy', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Ground Truth')
    ax2.set_ylabel('Predicted')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([lo, hi])
    ax2.set_ylim([lo, hi])
    ax2.set_aspect('equal')
    
    # ====== Plot 3: Error Distribution (Histogram) ====
    ax3 = axes[1, 0]
    tcn_error = np.abs(tcn_pred - gt)
    if lda_pred is not None:
        lda_error = np.abs(lda_pred - gt)
        ax3.hist(lda_error, bins=20, alpha=0.6, label='LDA', color='#3498db', edgecolor='navy')
        ax3.hist(tcn_error, bins=20, alpha=0.6, label='TCN', color='#e74c3c', edgecolor='darkred')
    else:
        ax3.hist(tcn_error, bins=20, alpha=0.7, label='TCN', color='#e74c3c', edgecolor='darkred')
    ax3.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Absolute Error')
    ax3.set_ylabel('Frequency')
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # ====== Plot 4: Metrics Comparison (Bar Chart) ====
    ax4 = axes[1, 1]
    
    # Calculate metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    metrics_data = {
        'MAE': [],
        'RMSE': [],
        'Pearson': [],
        'CCC': []
    }
    labels = []
    
    if lda_pred is not None:
        mae_lda = mean_absolute_error(gt, lda_pred)
        rmse_lda = np.sqrt(mean_squared_error(gt, lda_pred))
        pearson_lda = np.corrcoef(gt, lda_pred)[0, 1] if len(gt) > 1 else 0
        ccc_lda = _calculate_ccc(gt, lda_pred)
        
        metrics_data['MAE'].append(mae_lda)
        metrics_data['RMSE'].append(rmse_lda)
        metrics_data['Pearson'].append(pearson_lda)
        metrics_data['CCC'].append(ccc_lda)
        labels.append('LDA')
    
    mae_tcn = mean_absolute_error(gt, tcn_pred)
    rmse_tcn = np.sqrt(mean_squared_error(gt, tcn_pred))
    pearson_tcn = np.corrcoef(gt, tcn_pred)[0, 1] if len(gt) > 1 else 0
    ccc_tcn = _calculate_ccc(gt, tcn_pred)
    
    metrics_data['MAE'].append(mae_tcn)
    metrics_data['RMSE'].append(rmse_tcn)
    metrics_data['Pearson'].append(pearson_tcn)
    metrics_data['CCC'].append(ccc_tcn)
    labels.append('TCN')
    
    # Plot bars
    x = np.arange(len(metrics_data))
    width = 0.35
    
    for i, (metric_name, values) in enumerate(metrics_data.items()):
        if lda_pred is not None:
            ax4.bar(i - width/2, values[0], width, label='LDA' if i == 0 else '', color='#3498db', alpha=0.8)
            ax4.bar(i + width/2, values[1], width, label='TCN' if i == 0 else '', color='#e74c3c', alpha=0.8)
        else:
            ax4.bar(i, values[0], width, label='TCN' if i == 0 else '', color='#e74c3c', alpha=0.8)
    
    ax4.set_title('Metrics Comparison', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Score')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics_data.keys())
    ax4.legend(loc='best', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    all_metric_vals = [v for values in metrics_data.values() for v in values]
    max_metric = max(all_metric_vals) if all_metric_vals else 1.0
    min_metric = min(all_metric_vals) if all_metric_vals else 0.0
    if min_metric >= 0:
        ax4.set_ylim([0, max(1.0, max_metric * 1.2)])
    else:
        span = max_metric - min_metric
        pad = max(0.1, 0.2 * span)
        ax4.set_ylim([min_metric - pad, max_metric + pad])
    
    fig.suptitle(f'{target_name}: LDA vs TCN Student Model - Diagnostic Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def _calculate_ccc(y_true, y_pred):
    """Calculate Concordance Correlation Coefficient."""
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    
    numerator = 2 * cov
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    
    if denominator == 0:
        return 0.0
    return numerator / denominator