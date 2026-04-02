"""Text-based clinical report generation."""


def generate_audio_report(song_id, analysis_df=None, arousal_series=None, valence_series=None, tension_series=None):
    """Generate comprehensive clinical text report for a song.
    
    Args:
        song_id: Song identifier
        analysis_df: DataFrame with analysis results (alternative)
        arousal_series: Arousal time series values
        valence_series: Valence time series values
        tension_series: Tension time series values
    """
    import numpy as np
    
    # Extract statistics from series if provided
    if arousal_series is not None:
        arousal_mean = np.mean(arousal_series)
        arousal_std = np.std(arousal_series)
    else:
        arousal_mean = 0.5
        arousal_std = 0.1
    
    if valence_series is not None:
        valence_mean = np.mean(valence_series)
    else:
        valence_mean = 0.5
    
    if tension_series is not None:
        tension_mean = np.mean(tension_series)
    else:
        tension_mean = 0.5
    
    report_lines = [
        f'MMAS Clinical Report - Song {song_id}',
        '=' * 60,
        '',
        f'Arousal Profile: Mean={arousal_mean:.3f}, Std={arousal_std:.3f}',
        f'   Risk Level: {"ELEVATED" if arousal_mean > 0.6 else "STABLE"}',
        f'Valence Profile: Mean={valence_mean:.3f}',
        f'Tension Profile: Mean={tension_mean:.3f}',
        '',
        'Feature Summary: Analysis based on acoustic + symbolic features',
        'Modality: MMAS (Multimodal Affective State System)',
        '',
        'Clinical Recommendations:',
        f'  - {"Monitor closely for elevated arousal states" if arousal_mean > 0.6 else "Patient in stable emotional state"}',
        f'  - Valence suggests {"positive emotional tone" if valence_mean > 0.6 else "neutral to negative emotional tone"}',
    ]
    return '\n'.join(report_lines)
