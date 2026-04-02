"""EmoMusic dataset loading and preprocessing."""

import os
import pandas as pd
from pathlib import Path

from ..exceptions import DatasetNotFoundError


def load_emomusic_annotations(emomusic_root=None, csv_path=None):
    """
    Load EmoMusic frame-level annotations.
    
    Args:
        emomusic_root: Path to EmoMusic dataset folder.
        csv_path: Direct path to CSV file. If provided, emomusic_root is ignored.
        
    Returns:
        DataFrame with EmoMusic annotations.
        
    Raises:
        DatasetNotFoundError: If annotations not found.
    """
    if csv_path is not None:
        if not os.path.exists(csv_path):
            raise DatasetNotFoundError(f'EmoMusic CSV not found: {csv_path}')
        return pd.read_csv(csv_path)
    
    # Search for CSV candidates
    candidates = [
        'EmoMusic/emomusic_frame_level.csv',
        'EmoMusic/annotations/frame_level.csv',
        'emomusic_frame_level.csv',
    ]
    
    for candidate in candidates:
        if os.path.exists(candidate):
            return pd.read_csv(candidate)
    
    # If emomusic_root provided, search there
    if emomusic_root is not None:
        emo_path = Path(emomusic_root)
        for csv_file in emo_path.rglob('*.csv'):
            if 'frame' in csv_file.name:
                return pd.read_csv(csv_file)
    
    raise DatasetNotFoundError('EmoMusic annotations not found')
