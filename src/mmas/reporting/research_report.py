"""Comprehensive research-oriented report generation with detailed analysis and visualizations."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
from pathlib import Path


class ResearchReportGenerator:
    """Generates comprehensive research reports with detailed music analysis."""
    
    def __init__(self, output_manager):
        """
        Initialize report generator.
        
        Args:
            output_manager: PipelineOutputManager instance for saving outputs
        """
        self.output_manager = output_manager
        self.report_sections = []
    
    def generate_complete_analysis_report(
        self,
        song_id,
        arousal_series,
        valence_series,
        tension_series,
        acoustic_features_df,
        symbolic_features_df,
        student_preds,
        teacher1_preds,
        teacher2_preds,
        metrics_dict,
        feature_names=None,
        lda_results=None,
    ):
        """
        Generate complete research report with all available data.
        
        Args:
            song_id: Song identifier
            arousal_series: Arousal time series values
            valence_series: Valence time series values
            tension_series: Tension time series values
            acoustic_features_df: DataFrame with acoustic features
            symbolic_features_df: DataFrame with symbolic features
            student_preds: Student model predictions
            teacher1_preds: Teacher1 model predictions
            teacher2_preds: Teacher2 model predictions
            metrics_dict: Dictionary with evaluation metrics
            feature_names: List of feature names
            lda_results: LDA baseline results
        
        Returns:
            Path to generated markdown report
        """
        report = []
        
        # ====== HEADER ====
        report.append("# COMPREHENSIVE MUSIC EMOTION ANALYSIS REPORT [MMAS]")
        report.append("")
        report.append(f"**Song ID:** {song_id}")
        report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"**Analysis Tool:** MMAS (Multimodal Music Affective State)")
        report.append("")
        
        # ====== EXECUTIVE SUMMARY ====
        report.append("---")
        report.append("## Executive Summary")
        report.append("")
        arousal_mean = np.mean(arousal_series)
        valence_mean = np.mean(valence_series)
        tension_mean = np.mean(tension_series)
        
        report.append("### Emotional Profile")
        report.append(f"- **Arousal (Mean):** {arousal_mean:.3f} (Energy/Intensity level)")
        report.append(f"- **Valence (Mean):** {valence_mean:.3f} (Positivity/Happiness)")
        report.append(f"- **Tension (Mean):** {tension_mean:.3f} (Dynamic range)")
        report.append("")
        
        # Classify the song
        if arousal_mean > 0.65:
            arousal_class = "High Energy"
        elif arousal_mean > 0.35:
            arousal_class = "Moderate Energy"
        else:
            arousal_class = "Low Energy"
        
        if valence_mean > 0.65:
            valence_class = "Positive/Happy"
        elif valence_mean > 0.35:
            valence_class = "Neutral"
        else:
            valence_class = "Negative/Sad"
        
        report.append("### Emotional Classification")
        report.append(f"- **Arousal Class:** {arousal_class}")
        report.append(f"- **Valence Class:** {valence_class}")
        report.append(f"- **Emotional Quadrant:** {self._get_emotional_quadrant(valence_mean, arousal_mean)}")
        report.append("")
        
        # ====== SECTION 1: TEMPORAL ANALYSIS ====
        report.append("---")
        report.append("## Temporal Emotion Dynamics")
        report.append("")
        report.append("### Time-Series Statistics")
        
        stats = {
            'Arousal': arousal_series,
            'Valence': valence_series,
            'Tension': tension_series
        }
        
        stats_table = []
        for name, series in stats.items():
            stats_table.append(f"| {name} | {np.mean(series):.4f} | {np.std(series):.4f} | {np.min(series):.4f} | {np.max(series):.4f} |")
        
        report.append("| Dimension | Mean | Std Dev | Min | Max |")
        report.append("|-----------|------|---------|-----|-----|")
        report.extend(stats_table)
        report.append("")
        
        # Temporal patterns
        report.append("### Temporal Patterns")
        arousal_trend = self._detect_trend(arousal_series)
        report.append(f"- **Arousal Trend:** {arousal_trend}")
        report.append(f"- **Arousal Stability:** {self._calculate_stability(arousal_series):.3f} (0=chaotic, 1=stable)")
        report.append(f"- **Arousal Peak Location:** {np.argmax(arousal_series) / len(arousal_series) * 100:.1f}% through song")
        report.append("")
        
        # ====== SECTION 2: FEATURE ANALYSIS ====
        report.append("---")
        report.append("## Feature Analysis")
        report.append("")
        
        # Acoustic features
        report.append("### Acoustic Features")
        if acoustic_features_df is not None and not acoustic_features_df.empty:
            report.append(f"- **Total Features:** {acoustic_features_df.shape[1]}")
            report.append(f"- **Mean Feature Magnitude:** {acoustic_features_df.mean().mean():.4f}")
            report.append(f"- **Feature Correlation:** {acoustic_features_df.corr().values.flatten().mean():.4f}")
            
            top_var_features = acoustic_features_df.var().nlargest(5)
            report.append(f"- **Top 5 Varying Features:**")
            for feat, var in top_var_features.items():
                report.append(f"  - {feat}: {var:.6f}")
            report.append("")
        
        # Symbolic features
        report.append("### Symbolic (Musical Structure) Features")
        if symbolic_features_df is not None and not symbolic_features_df.empty:
            report.append(f"- **Total Features:** {symbolic_features_df.shape[1]}")
            report.append(f"- **Mean Feature Value:** {symbolic_features_df.mean().mean():.4f}")
            report.append(f"- **Feature Variance:** {symbolic_features_df.var().mean():.4f}")
            
            top_var_features = symbolic_features_df.var().nlargest(5)
            report.append(f"- **Top 5 Varying Features:**")
            for feat, var in top_var_features.items():
                report.append(f"  - {feat}: {var:.6f}")
            report.append("")
        
        # ====== SECTION 3: MODEL COMPARISON ====
        report.append("---")
        report.append("## Model Comparison & Performance")
        report.append("")
        
        report.append("### Prediction Methods")
        report.append("")
        
        if student_preds is not None:
            report.append("**Student Model (Dual-Teacher KD):**")
            report.append(f"- Architecture: TCN + MultiheadAttention")
            report.append(f"- Teachers: DEAM Teacher + PMEmo Teacher")
            report.append(f"- Predictions (Arousal): Mean={np.mean(student_preds[:, 0]):.4f}, Std={np.std(student_preds[:, 0]):.4f}")
            report.append("")
        
        if teacher1_preds is not None:
            report.append("**Teacher1 Model (DEAM-Trained):**")
            report.append(f"- Architecture: 3-layer MLP (128-128)")
            report.append(f"- Predictions (Arousal): Mean={np.mean(teacher1_preds[:, 0]):.4f}, Std={np.std(teacher1_preds[:, 0]):.4f}")
            report.append("")
        
        if teacher2_preds is not None:
            report.append("**Teacher2 Model (PMEmo-Trained):**")
            report.append(f"- Architecture: 3-layer MLP (128-128)")
            report.append(f"- Predictions (Arousal): Mean={np.mean(teacher2_preds[:, 0]):.4f}, Std={np.std(teacher2_preds[:, 0]):.4f}")
            report.append("")
        
        # ====== SECTION 4: METRICS & RESULTS ====
        report.append("---")
        report.append("## Evaluation Metrics")
        report.append("")
        
        if metrics_dict and 'evaluation_metrics' in metrics_dict:
            report.append("### Performance Metrics")
            metrics = metrics_dict['evaluation_metrics']
            for metric_name, metric_val in metrics.items():
                report.append(f"- **{metric_name}:** {metric_val:.4f}")
            report.append("")
        
        if lda_results:
            report.append("### LDA Baseline Results")
            for target, result in lda_results.items():
                ccc = result.get('ccc', 0)
                rmse = result.get('rmse', 0)
                report.append(f"- **{target}:** CCC={ccc:.4f}, RMSE={rmse:.4f}")
            report.append("")
        
        # ====== SECTION 5: RECOMMENDATIONS FOR USAGE ====
        report.append("---")
        report.append("## Research Applications & Recommendations")
        report.append("")
        
        recommendations = self._generate_recommendations(
            arousal_mean, valence_mean,
            np.std(arousal_series), np.std(valence_series)
        )
        
        for rec in recommendations:
            report.append(f"- {rec}")
        report.append("")
        
        # ====== SECTION 6: VISUALIZATIONS ====
        report.append("---")
        report.append("## Detailed Visualizations")
        report.append("")
        
        # Generate all plots
        plots_info = self._generate_all_plots(
            song_id, arousal_series, valence_series, tension_series,
            acoustic_features_df, symbolic_features_df,
            student_preds, teacher1_preds, teacher2_preds
        )
        
        for plot_path, plot_title, plot_desc in plots_info:
            rel_path = plot_path.relative_to(self.output_manager.base_dir)
            report.append(f"### {plot_title}")
            report.append(f"{plot_desc}")
            report.append(f"![{plot_title}]({rel_path})")
            report.append("")
        
        # ====== FOOTER ====
        report.append("---")
        report.append("## Data & Metadata")
        report.append("")
        report.append(f"- **Analysis Dimensions:** {len(arousal_series)} frames")
        report.append(f"- **Acoustic Features:** {acoustic_features_df.shape[1] if acoustic_features_df is not None else 0}")
        report.append(f"- **Symbolic Features:** {symbolic_features_df.shape[1] if symbolic_features_df is not None else 0}")
        report.append(f"- **Report Generated:** {datetime.now().isoformat()}")
        report.append("")
        report.append("---")
        report.append("*This report provides comprehensive analysis for research purposes.*")
        report.append("*Use case: Music information retrieval, emotion recognition benchmarking, model comparison*")
        
        # Save report
        report_text = '\n'.join(report)
        report_path = self.output_manager.save_report(report_text, f'research_report_{song_id}.md')
        
        return report_path
    
    def _get_emotional_quadrant(self, valence, arousal):
        """Classify song into emotional quadrant."""
        if arousal > 0.5 and valence > 0.5:
            return "Happy-Energetic (Top-Right)"
        elif arousal <= 0.5 and valence > 0.5:
            return "Happy-Calm (Top-Left)"
        elif arousal <= 0.5 and valence <= 0.5:
            return "Sad-Calm (Bottom-Left)"
        else:
            return "Sad-Energetic (Bottom-Right)"
    
    def _detect_trend(self, series):
        """Detect overall trend in time series."""
        if len(series) > 5:
            first_half = np.mean(series[:len(series)//2])
            second_half = np.mean(series[len(series)//2:])
            diff = second_half - first_half
            if abs(diff) < 0.05:
                return "Stable"
            elif diff > 0:
                return "Increasing (crescendo)"
            else:
                return "Decreasing (diminuendo)"
        return "Insufficient data"
    
    def _calculate_stability(self, series):
        """Calculate stability score (0=chaotic, 1=stable)."""
        if len(series) < 2:
            return 1.0
        return 1.0 - np.mean(np.abs(np.diff(series)))
    
    def _generate_recommendations(self, arousal_mean, valence_mean, arousal_std, valence_std):
        """Generate research recommendations based on audio properties."""
        recommendations = []
        
        if arousal_mean > 0.7 and valence_mean > 0.7:
            recommendations.append("**Perfect for:** Fitness/workout content, motivational use cases")
            recommendations.append("**Caution:** May cause overstimulation in relaxation contexts")
        
        if arousal_mean < 0.3 and valence_mean < 0.3:
            recommendations.append("**Perfect for:** Sleep/relaxation applications, meditation")
            recommendations.append("**Caution:** May induce depressive states; use context carefully")
        
        if arousal_std > 0.3:
            recommendations.append("**Notable Pattern:** High emotional variability - good for emotion change detection research")
        
        if valence_std > 0.3:
            recommendations.append("**Notable Pattern:** Dynamic mood shifts - suitable for mood-tracking applications")
        
        if 0.4 < arousal_mean < 0.6 and 0.4 < valence_mean < 0.6:
            recommendations.append("**Versatile:** Moderate emotional profile - suitable for general background music")
        
        return recommendations if recommendations else ["General purpose music - suitable for most contexts"]
    
    def _generate_all_plots(self, song_id, arousal_series, valence_series, tension_series,
                            acoustic_features_df, symbolic_features_df,
                            student_preds, teacher1_preds, teacher2_preds):
        """
        Generate all visualization plots.
        
        Returns:
            List of (plot_path, title, description) tuples
        """
        plots = []
        
        # ====== PLOT 1: Temporal Evolution ====
        fig = plt.figure(figsize=(14, 8))
        gs = gridspec.GridSpec(3, 1, hspace=0.3)
        
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(arousal_series, linewidth=2, color='#e74c3c', label='Arousal')
        ax1.fill_between(range(len(arousal_series)), arousal_series, alpha=0.3, color='#e74c3c')
        ax1.set_ylabel('Arousal', fontsize=11, fontweight='bold')
        ax1.set_title(f'Song {song_id}: Temporal Emotion Dynamics', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        ax1.legend(loc='upper right')
        
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(valence_series, linewidth=2, color='#2ecc71', label='Valence')
        ax2.fill_between(range(len(valence_series)), valence_series, alpha=0.3, color='#2ecc71')
        ax2.set_ylabel('Valence', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
        ax2.legend(loc='upper right')
        
        ax3 = fig.add_subplot(gs[2])
        ax3.plot(tension_series, linewidth=2, color='#f39c12', label='Tension')
        ax3.fill_between(range(len(tension_series)), tension_series, alpha=0.3, color='#f39c12')
        ax3.set_ylabel('Tension', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Frame Index', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1])
        ax3.legend(loc='upper right')
        
        plt.tight_layout()
        path = self.output_manager.save_plot(fig, f'temporal_dynamics_{song_id}.png')
        plots.append((path, "Temporal Evolution", "Time-series plots showing emotional dimensions across the song duration."))
        plt.close(fig)
        
        # ====== PLOT 2: 2D Emotion Space (Valence-Arousal) ====
        fig, ax = plt.subplots(figsize=(10, 10))
        
        scatter = ax.scatter(valence_series, arousal_series, c=range(len(arousal_series)),
                            cmap='viridis', s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
        ax.arrow(0.5, 0.5, valence_series[-1]-0.5, arousal_series[-1]-0.5, 
                head_width=0.03, head_length=0.03, fc='red', ec='red', alpha=0.5)
        
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        
        ax.text(0.75, 0.75, 'Happy-Energetic', ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        ax.text(0.25, 0.75, 'Happy-Calm', ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='green', alpha=0.3))
        ax.text(0.25, 0.25, 'Sad-Calm', ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='blue', alpha=0.3))
        ax.text(0.75, 0.25, 'Sad-Energetic', ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Time (Frames)', fontweight='bold')
        
        ax.set_xlabel('Valence (Positivity)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Arousal (Energy)', fontsize=12, fontweight='bold')
        ax.set_title(f'Song {song_id}: Emotion Space Trajectory', fontsize=13, fontweight='bold')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        
        path = self.output_manager.save_plot(fig, f'emotion_space_{song_id}.png')
        plots.append((path, "Emotion Space Trajectory", "2D visualization of song movement through the valence-arousal space."))
        plt.close(fig)
        
        # ====== PLOT 3: Distribution Analysis ====
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        axes[0].hist(arousal_series, bins=20, color='#e74c3c', edgecolor='black', alpha=0.7)
        axes[0].set_title('Arousal Distribution', fontweight='bold')
        axes[0].set_xlabel('Value')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        axes[1].hist(valence_series, bins=20, color='#2ecc71', edgecolor='black', alpha=0.7)
        axes[1].set_title('Valence Distribution', fontweight='bold')
        axes[1].set_xlabel('Value')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        axes[2].hist(tension_series, bins=20, color='#f39c12', edgecolor='black', alpha=0.7)
        axes[2].set_title('Tension Distribution', fontweight='bold')
        axes[2].set_xlabel('Value')
        axes[2].set_ylabel('Frequency')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        path = self.output_manager.save_plot(fig, f'distributions_{song_id}.png')
        plots.append((path, "Distribution Analysis", "Histograms showing the distribution of each emotional dimension."))
        plt.close(fig)
        
        # ====== PLOT 4: Model Predictions Comparison ====
        if student_preds is not None or teacher1_preds is not None or teacher2_preds is not None:
            fig, ax = plt.subplots(figsize=(14, 6))
            
            x = np.arange(min(len(arousal_series), 
                            len(student_preds) if student_preds is not None else len(arousal_series))) if student_preds is not None else np.arange(len(arousal_series))
            
            ax.plot(arousal_series[:len(x)], linewidth=2.5, label='Ground Truth', color='black', linestyle='--', alpha=0.7)
            
            if student_preds is not None:
                ax.plot(student_preds[:len(x), 0], linewidth=2, label='Student (Dual-Teacher KD)', color='#e74c3c', alpha=0.8)
            
            if teacher1_preds is not None:
                ax.plot(teacher1_preds[:len(x), 0], linewidth=2, label='Teacher1 (DEAM)', color='#3498db', alpha=0.7)
            
            if teacher2_preds is not None:
                ax.plot(teacher2_preds[:len(x), 0], linewidth=2, label='Teacher2 (PMEmo)', color='#2ecc71', alpha=0.7)
            
            ax.set_xlabel('Frame Index', fontsize=11, fontweight='bold')
            ax.set_ylabel('Predicted Arousal', fontsize=11, fontweight='bold')
            ax.set_title(f'Song {song_id}: Model Predictions Comparison', fontsize=13, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1])
            
            plt.tight_layout()
            path = self.output_manager.save_plot(fig, f'model_comparison_{song_id}.png')
            plots.append((path, "Model Predictions", "Comparison of student and teacher model predictions against ground truth."))
            plt.close(fig)
        
        # ====== PLOT 5: Feature Heatmap (Acoustic) ====
        if acoustic_features_df is not None and not acoustic_features_df.empty and len(acoustic_features_df.columns) > 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Normalize and sample features for visualization
            features_sample = acoustic_features_df.iloc[::max(1, len(acoustic_features_df)//100)]
            features_norm = (features_sample - features_sample.min()) / (features_sample.max() - features_sample.min() + 1e-8)
            
            im = ax.imshow(features_norm.values.T, aspect='auto', cmap='magma', interpolation='nearest')
            ax.set_xlabel('Frame Index (sampled)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Feature Index', fontsize=11, fontweight='bold')
            ax.set_title(f'Song {song_id}: Acoustic Feature Activations', fontsize=13, fontweight='bold')
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Normalized Activation', fontweight='bold')
            
            plt.tight_layout()
            path = self.output_manager.save_plot(fig, f'acoustic_features_{song_id}.png')
            plots.append((path, "Acoustic Features", "Heatmap of normalized acoustic feature values over time."))
            plt.close(fig)
        
        # ====== PLOT 6: Correlation Matrix ====
        if acoustic_features_df is not None and not acoustic_features_df.empty:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            sample_size = min(10, len(acoustic_features_df.columns))
            features_to_plot = acoustic_features_df.iloc[:, :sample_size]
            corr_matrix = features_to_plot.corr()
            
            im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
            ax.set_xticks(range(len(corr_matrix)))
            ax.set_yticks(range(len(corr_matrix)))
            ax.set_xticklabels([f'F{i}' for i in range(len(corr_matrix))], rotation=45)
            ax.set_yticklabels([f'F{i}' for i in range(len(corr_matrix))])
            ax.set_title(f'Song {song_id}: Feature Correlation Matrix', fontsize=13, fontweight='bold')
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Correlation', fontweight='bold')
            
            plt.tight_layout()
            path = self.output_manager.save_plot(fig, f'feature_correlation_{song_id}.png')
            plots.append((path, "Feature Correlation", "Correlation matrix of top acoustic features."))
            plt.close(fig)
        
        return plots
