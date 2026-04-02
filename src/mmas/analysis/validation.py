"""Baseline comparison: MFCC-only SVM."""

import os
import pandas as pd
import numpy as np
import librosa
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr


def train_baseline_svm(df, audio_dir, target_col):
    """Train MFCC-only SVM baseline."""
    # Extract MFCCs for all songs
    baseline_rows = []
    
    for song_id in df['Song_ID'].unique():
        audio_file = os.path.join(audio_dir, f'{song_id}.mp3')
        if not os.path.exists(audio_file):
            continue
        
        try:
            y_audio, sr = librosa.load(audio_file, sr=22050)
            hop = int(sr * 0.5)
            mfccs = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=13, hop_length=hop).T
            
            song_rows = df[df['Song_ID'] == song_id]
            n = min(len(mfccs) - 30, len(song_rows))
            if n <= 0:
                continue
            
            for j in range(n):
                row = {'Song_ID': song_id}
                for k in range(13):
                    row[f'mfcc_{k}'] = mfccs[30 + j, k]
                if target_col in song_rows.columns:
                    row['Target'] = song_rows.iloc[j][target_col]
                baseline_rows.append(row)
        except:
            continue
    
    baseline_df = pd.DataFrame(baseline_rows).dropna()
    mfcc_cols = [f'mfcc_{k}' for k in range(13)]
    
    X = StandardScaler().fit_transform(baseline_df[mfcc_cols].values)
    y = baseline_df['Target'].values
    
    svr = SVR(kernel='rbf', C=1.0)
    y_pred = cross_val_predict(svr, X, y, cv=3)
    
    r, p = pearsonr(y, y_pred)
    return r
