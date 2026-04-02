"""OpenSMILE acoustic features (Branch A alternative)."""

import os
import pandas as pd
import numpy as np


_PMEMO_STATIC_CACHE: dict[str, pd.DataFrame] = {}


# OpenSMILE feature column mapping
ACOUSTIC_FEATURE_MAP = {
    'Acoustic_RMS':               ('pcm_rmsenergy_sma_amean', 'pcm_rmsenergy_sma_stddev'),
    'Acoustic_ZCR':               ('pcm_zcr_sma_amean', 'pcm_zcr_sma_stddev'),
    'Acoustic_Flux':              ('pcm_fftmag_spectralflux_sma_amean', 'pcm_fftmag_spectralflux_sma_stddev'),
    'Acoustic_SpectralCentroid':  ('pcm_fftmag_spectralcentroid_sma_amean', 'pcm_fftmag_spectralcentroid_sma_stddev'),
    'Acoustic_SpectralEntropy':   ('pcm_fftmag_spectralentropy_sma_amean', 'pcm_fftmag_spectralentropy_sma_stddev'),
    'Acoustic_SpectralVariance':  ('pcm_fftmag_spectralvariance_sma_amean', 'pcm_fftmag_spectralvariance_sma_stddev'),
    'Acoustic_SpectralSkewness':  ('pcm_fftmag_spectralskewness_sma_amean', 'pcm_fftmag_spectralskewness_sma_stddev'),
    'Acoustic_SpectralKurtosis':  ('pcm_fftmag_spectralkurtosis_sma_amean', 'pcm_fftmag_spectralkurtosis_sma_stddev'),
    'Acoustic_Sharpness':         ('pcm_fftmag_psysharpness_sma_amean', 'pcm_fftmag_psysharpness_sma_stddev'),
    'Acoustic_Harmonicity':       ('pcm_fftmag_spectralharmonicity_sma_amean', 'pcm_fftmag_spectralharmonicity_sma_stddev'),
    'Acoustic_F0':                ('f0final_sma_amean', 'f0final_sma_stddev'),
    'Acoustic_HNR':               ('loghnr_sma_amean', 'loghnr_sma_stddev'),
    'Acoustic_Jitter':            ('jitterlocal_sma_amean', 'jitterlocal_sma_stddev'),
    'Acoustic_Shimmer':           ('shimmerlocal_sma_amean', 'shimmerlocal_sma_stddev'),
    'Acoustic_FBand250_650':      ('pcm_fftmag_fband250-650_sma_amean', 'pcm_fftmag_fband250-650_sma_stddev'),
    'Acoustic_FBand1000_4000':    ('pcm_fftmag_fband1000-4000_sma_amean', 'pcm_fftmag_fband1000-4000_sma_stddev'),
    'Acoustic_Rolloff50':         ('pcm_fftmag_spectralrolloff50.0_sma_amean', 'pcm_fftmag_spectralrolloff50.0_sma_stddev'),
    'Acoustic_Rolloff90':         ('pcm_fftmag_spectralrolloff90.0_sma_amean', 'pcm_fftmag_spectralrolloff90.0_sma_stddev'),
    'Acoustic_MFCC1':             ('pcm_fftmag_mfcc_sma[1]_amean', 'pcm_fftmag_mfcc_sma[1]_stddev'),
    'Acoustic_MFCC2':             ('pcm_fftmag_mfcc_sma[2]_amean', 'pcm_fftmag_mfcc_sma[2]_stddev'),
    'Acoustic_MFCC3':             ('pcm_fftmag_mfcc_sma[3]_amean', 'pcm_fftmag_mfcc_sma[3]_stddev'),
    'Acoustic_MFCC4':             ('pcm_fftmag_mfcc_sma[4]_amean', 'pcm_fftmag_mfcc_sma[4]_stddev'),
    'Acoustic_MFCC5':             ('pcm_fftmag_mfcc_sma[5]_amean', 'pcm_fftmag_mfcc_sma[5]_stddev'),
    'Acoustic_MFCC6':             ('pcm_fftmag_mfcc_sma[6]_amean', 'pcm_fftmag_mfcc_sma[6]_stddev'),
    'Acoustic_MFCC7':             ('pcm_fftmag_mfcc_sma[7]_amean', 'pcm_fftmag_mfcc_sma[7]_stddev'),
}


def load_acoustic_opensmile(song_id, features_dir):
    """Load OpenSMILE pre-extracted features for a song."""
    feature_file = os.path.join(features_dir, f'{song_id}.csv')
    if not os.path.exists(feature_file):
        static_candidates = [
            os.path.join(features_dir, 'static_features.csv'),
            os.path.join(os.path.dirname(features_dir), 'static_features.csv'),
            os.path.join(os.path.dirname(os.path.dirname(features_dir)), 'features', 'static_features.csv'),
        ]
        static_csv = next((p for p in static_candidates if os.path.exists(p)), None)
        if static_csv is None:
            print(f'Feature file not found: {feature_file}')
            return None

        if static_csv not in _PMEMO_STATIC_CACHE:
            static_df = pd.read_csv(static_csv)
            static_df.columns = [c.strip().lower() for c in static_df.columns]
            _PMEMO_STATIC_CACHE[static_csv] = static_df

        static_df = _PMEMO_STATIC_CACHE[static_csv]
        if 'musicid' not in static_df.columns:
            print(f"PMEmo static features missing 'musicId' column: {static_csv}")
            return None

        row_df = static_df[static_df['musicid'] == int(song_id)]
        if row_df.empty:
            print(f'PMEmo static features missing song {song_id} in {static_csv}')
            return None

        row = row_df.iloc[0]
        out_dict = {}
        missing = []
        available = set(static_df.columns)

        for feature_name, (amean_col, stddev_col) in ACOUSTIC_FEATURE_MAP.items():
            alt_amean = amean_col.replace('pcm_fftmag_', '') if 'pcm_fftmag_mfcc_' in amean_col else amean_col
            alt_stddev = stddev_col.replace('pcm_fftmag_', '') if 'pcm_fftmag_mfcc_' in stddev_col else stddev_col

            use_amean = amean_col if amean_col in available else (alt_amean if alt_amean in available else None)
            use_stddev = stddev_col if stddev_col in available else (alt_stddev if alt_stddev in available else None)

            if use_amean is not None:
                out_dict[feature_name] = np.array([float(row[use_amean])], dtype=np.float32)
                if use_stddev is not None:
                    out_dict[f'{feature_name}_Std'] = np.array([float(row[use_stddev])], dtype=np.float32)
            else:
                missing.append(feature_name)

        if not out_dict:
            print(f'No PMEmo static OpenSMILE features loaded for Song {song_id}')
            return None

        out = pd.DataFrame(out_dict)
        out.insert(0, 'frametime', np.array([0.0], dtype=np.float32))
        print(f'Branch A (OpenSMILE static fallback): shape={out.shape}, missing={len(missing)}')
        return out
    
    try:
        df = pd.read_csv(feature_file, sep=',')
        if len(df.columns) < 5:
            df = pd.read_csv(feature_file, sep=';')
    except Exception:
        df = pd.read_csv(feature_file, sep=';')
    
    df.columns = [c.strip().lower() for c in df.columns]
    available = set(df.columns)
    
    out_dict = {}
    missing = []
    
    for feature_name, (amean_col, stddev_col) in ACOUSTIC_FEATURE_MAP.items():
        if amean_col in available:
            out_dict[feature_name] = df[amean_col].values
            if stddev_col in available:
                out_dict[f'{feature_name}_Std'] = df[stddev_col].values
        else:
            missing.append(feature_name)
    
    if not out_dict:
        print(f'No features loaded for Song {song_id}')
        return None
    
    out = pd.DataFrame(out_dict)
    if 'frametime' in available:
        out.insert(0, 'frametime', df['frametime'].values)
    
    print(f'Branch A (OpenSMILE): shape={out.shape}, missing={len(missing)}')
    return out
