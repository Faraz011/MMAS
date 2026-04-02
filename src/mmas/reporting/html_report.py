"""HTML report card generation with interactive visualizations."""


def render_report_card(song_id, analysis_df, clinical_bundle=None):
    """Generate HTML report card for a song with visualizations."""
    html = f'''
    <div style="border:1px solid #ccc;padding:20px;margin-bottom:20px;border-radius:8px">
        <h2>Song {song_id}</h2>
        <p>Arousal: [score]</p>
        <p>Tension: [score]</p>
        <p>Recommended for: [labels]</p>
        <p>Use with caution: [labels]</p>
    </div>
    '''
    return html
