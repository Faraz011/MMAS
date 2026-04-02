"""PMEmo2019 dataset loading and preprocessing."""

import os
import pandas as pd
from pathlib import Path

from ..exceptions import DatasetNotFoundError


def load_pmemo2019_annotations(pmemo_root=None, csv_path=None):
    """
    Load PMEmo2019 frame-level annotations.
    
    Args:
        pmemo_root: Path to PMEmo2019 dataset folder.
        csv_path: Direct path to CSV file. If provided, pmemo_root is ignored.
        
    Returns:
        DataFrame with PMEmo2019 annotations.
        
    Raises:
        DatasetNotFoundError: If annotations not found.
    """
    if csv_path is not None:
        if not os.path.exists(csv_path):
            raise DatasetNotFoundError(f'PMEmo2019 CSV not found: {csv_path}')
        return pd.read_csv(csv_path)
    
    # Search for CSV candidates
    candidates = [
        'PMEmo2019/PMEmo2019/annotations/dynamic_annotations_std.csv',
        'PMEmo2019/PMEmo2019/annotations/dynamic_annotations.csv',
    ]
    
    for candidate in candidates:
        if os.path.exists(candidate):
            return pd.read_csv(candidate)
    
    # If pmemo_root provided, search there
    if pmemo_root is not None:
        pmemo_path = Path(pmemo_root)
        for csv_file in pmemo_path.rglob('*annotations*.csv'):
            return pd.read_csv(csv_file)
    
    raise DatasetNotFoundError('PMEmo2019 annotations not found')
