"""LDA interpretation and feature weight analysis."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def extract_lda_weights(lda_results, feature_names):
    """Extract and interpret LDA weights."""
    weights = lda_results['weights']
    df = pd.DataFrame({
        'Feature': feature_names,
        'Weight': weights,
        'Abs_Weight': np.abs(weights)
    }).sort_values('Abs_Weight', ascending=False)
    return df


def plot_feature_weights(lda_results_dict, feature_names, top_k=15):
    """Plot top feature weights per target."""
    fig, axes = plt.subplots(1, len(lda_results_dict), figsize=(15, 5))
    
    for ax, (target, res) in zip(axes, lda_results_dict.items()):
        weights_df = extract_lda_weights(res, feature_names)
        top = weights_df.head(top_k)
        
        ax.barh(top['Feature'], top['Weight'])
        ax.set_title(f'{target} - Top {top_k} Features')
        ax.set_xlabel('LDA Weight')
    
    plt.tight_layout()
    return fig
