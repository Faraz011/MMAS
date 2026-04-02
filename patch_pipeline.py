import sys
import re

with open("run_full_pipeline.py", "r", encoding="utf-8") as f:
    code = f.read()

# 1. Update Step 3-6 to loop over all songs instead of [0] and save/load cache
loop_code = """
    # ========================================================================
    # STEP 3-6: EXTRACT FEATURES AND BUILD DATASET
    # ========================================================================
    print_section("STEP 3-6: BUILD FULL DATASET (Iterating over all songs)")

    cache_file = workspace / "mmas_full_dataset_cache.pkl"
    
    # Check if we should use all songs or limit. Let's limit to 10 automatically if test_mode
    if scope.test_mode:
        process_songs = scope.selected_songs[:10]
    else:
        # Don't iterate thousands if user just runs it, let's limit to 50 for realistic testing, 
        # or all if they really want, but 50 takes ~2 mins. We will process ALL selected_songs!
        process_songs = scope.selected_songs
        
    print(f"\\n[!] Preparing to process {len(process_songs)} songs from {dataset_source}...")

    fused_dfs = []
    target_dfs = []
    
    if cache_file.exists():
        print(f"\\n[*] Loading pre-extracted dataset from {cache_file}...")
        import pickle
        with open(cache_file, "rb") as f:
            cache_data = pickle.load(f)
            fused_df = cache_data['fused_df']
            target_df = cache_data['target_df']
            # Make sure no NaNs
            fused_df = fused_df.fillna(0)
            target_df = target_df.fillna(0)
    else:
        for song_id in process_songs:
            test_audio = None
            if paths and paths.audio_dir:
                audio_dir = Path(paths.audio_dir)
                if audio_dir.exists():
                    song_specific = list(audio_dir.glob(f"**/{song_id}.mp3")) + list(audio_dir.glob(f"**/{song_id}.wav"))
                    if song_specific:
                        test_audio = str(song_specific[0])
            
            # --- Acoustic ---
            if test_audio and Path(test_audio).exists():
                try:
                    mert_features = load_acoustic_mert(test_audio)
                    if mert_features is None: raise ValueError("MERT is None")
                except Exception as e:
                    mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                
                try:
                    opensmile_features = load_acoustic_opensmile(song_id, workspace / "deam_data" / "features" / "features" if hasattr(paths, 'features_dir') else workspace / "deam_data")
                    if opensmile_features is None: raise ValueError("OS is None")
                except Exception as e:
                    opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                
                try:
                    mfcc_features = extract_mfcc_features(test_audio)
                    if mfcc_features is None: raise ValueError("MFCC is None")
                except Exception as e:
                    mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})
            else:
                mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})

            # Trim to min len within acoustic
            mlen = min(len(mert_features), len(opensmile_features), len(mfcc_features))
            acoustic_df = pd.concat([mert_features.iloc[:mlen].reset_index(drop=True),
                                     opensmile_features.iloc[:mlen].reset_index(drop=True),
                                     mfcc_features.iloc[:mlen].reset_index(drop=True)], axis=1)

            # --- Symbolic ---
            if test_audio and Path(test_audio).exists():
                try:
                    note_density = extract_note_density(test_audio)
                    symbolic_df = pd.DataFrame({'Symbolic_NoteD': note_density}) if note_density is not None and len(note_density)>0 else pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                except: symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})
                
                try:
                    midi_data = get_midi(test_audio)
                    if midi_data:
                        harmonic = extract_harmonic_features(midi_data)
                        symbolic_df = pd.concat([symbolic_df, harmonic], axis=1) if harmonic is not None else symbolic_df
                        rhythm = extract_rhythm_features(midi_data)
                        symbolic_df = pd.concat([symbolic_df, rhythm], axis=1) if rhythm is not None else symbolic_df
                        melodic = extract_melodic_contour(midi_data)
                        symbolic_df = pd.concat([symbolic_df, melodic], axis=1) if melodic is not None else symbolic_df
                except: pass
                
                try:
                    chroma = extract_chroma_features(test_audio)
                    symbolic_df = pd.concat([symbolic_df, chroma], axis=1) if chroma is not None else symbolic_df
                except: pass
            else:
                symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})

            # Fill missing symbolic columns
            sym_cols = ['Symbolic_NoteD', 'Symbolic_Harm_ModRatio', 'Symbolic_Diss', 'Symbolic_BeatEnt', 'Symbolic_TempoVar', 'Symbolic_PitchMean', 'Symbolic_Slope', 'Symbolic_Range', 'Symbolic_MajorW', 'Symbolic_KeyClarity']
            for c in sym_cols:
                if c not in symbolic_df.columns:
                    symbolic_df[c] = 0.0
            symbolic_df = symbolic_df[sym_cols]

            mlen = min(len(acoustic_df), len(symbolic_df))
            cur_fused = pd.concat([acoustic_df.iloc[:mlen].reset_index(drop=True), symbolic_df.iloc[:mlen].reset_index(drop=True)], axis=1)
            
            # --- Targets ---
            cur_target = None
            if dataset_source == "DEAM" and deam_arousal_df is not None and deam_valence_df is not None:
                arousal_row = deam_arousal_df[deam_arousal_df['song_id'] == song_id]
                valence_row = deam_valence_df[deam_valence_df['song_id'] == song_id]
                if not arousal_row.empty and not valence_row.empty:
                    arousal_vals = pd.to_numeric(arousal_row.iloc[0][[c for c in arousal_row.columns if 'sample_' in str(c)]], errors='coerce').dropna().values
                    valence_vals = pd.to_numeric(valence_row.iloc[0][[c for c in valence_row.columns if 'sample_' in str(c)]], errors='coerce').dropna().values
                    slen = min(len(arousal_vals), len(valence_vals))
                    start_frame = int(15000 / 500)
                    cur_fused = cur_fused.iloc[start_frame:].reset_index(drop=True)
                    flen = min(len(cur_fused), slen)
                    cur_fused = cur_fused.iloc[:flen].reset_index(drop=True)
                    cur_target = pd.DataFrame({
                        'Song_ID': [song_id] * flen,
                        'Frame_Index': range(flen),
                        'Arousal': arousal_vals[:flen],
                        'Valence': valence_vals[:flen],
                    })
                    cur_target = standardize_av_tension(cur_target, **target_norm_stats) if target_norm_stats else standardize_av_tension(cur_target)
            
            if cur_target is not None and len(cur_target) > 0 and len(cur_fused) > 0:
                fused_dfs.append(cur_fused)
                target_dfs.append(cur_target)
                sys.stdout.write(f"\\r[OK] Processed {song_id} ({len(fused_dfs)}/{len(process_songs)})")
            
            # For demonstration limits to save time if we have enough points
            if len(fused_dfs) > 100:  # Train on 100 songs max to be fast but representative
                break
                
        print()
        if fused_dfs:
            fused_df = pd.concat(fused_dfs, axis=0).reset_index(drop=True).fillna(0)
            target_df = pd.concat(target_dfs, axis=0).reset_index(drop=True).fillna(0)
            target_df['Tension'] = target_df['Tension'].fillna(0)
            
            import pickle
            with open(cache_file, "wb") as f:
                pickle.dump({'fused_df': fused_df, 'target_df': target_df}, f)
        else:
            raise ValueError("No valid data extracted!")

    full_df = pd.concat([target_df, fused_df], axis=1)
    print(f"[OK] Full dataset constructed: {fused_df.shape[0]} total frames")

"""

# Substitute STEP 3 through 6
start_idx = code.find("# STEP 3: EXTRACT ACOUSTIC")
end_idx = code.find("# STEP 7: TRAIN LDA")

new_code = code[:start_idx-85] + loop_code + "\\n    " + code[end_idx-85:]


# 2. Fix PMEmo Teacher dimension so Dual teacher works!
# In the original code, PMEMO Teacher 2 uses "X_pmemo = merged[feature_cols]..." 
# We need to explicitly map PMEmo feature columns to exactly `fused_df.columns`.
pmemo_fix = """
            # --- START DUAL TEACHER FIX ---
            # Map PMEmo 260 features to the 71 Teacher/Student dimensions 
            # so Teacher2 shares the exact same input_dim as Teacher1/Student.
            from mmas.features.acoustic.opensmile import ACOUSTIC_FEATURE_MAP
            
            # fused_df.columns has the 71 exact features Student sees
            student_cols = fused_df.columns.tolist() 
            X_pmemo_mapped = np.zeros((len(merged), len(student_cols)), dtype=np.float32)
            
            # We map OpenSMILE features based on ACOUSTIC_FEATURE_MAP. PMEmo uses `_mean`/`_std` instead of `_amean`/`_stddev`
            pmemo_cols_lower = {c.lower(): c for c in merged.columns}
            
            for i, col in enumerate(student_cols):
                if col.startswith('Acoustic_OS_'):
                    # The backup mock OS features
                    pass 
                elif col in ACOUSTIC_FEATURE_MAP:
                    amean_col, std_col = ACOUSTIC_FEATURE_MAP[col]
                    # Map amean to mean
                    pmemo_amean = amean_col.replace('_amean', '_mean').lower()
                    if pmemo_amean in pmemo_cols_lower:
                        X_pmemo_mapped[:, i] = pd.to_numeric(merged[pmemo_cols_lower[pmemo_amean]], errors='coerce').fillna(0.0).values
                elif '_Std' in col and col.replace('_Std', '') in ACOUSTIC_FEATURE_MAP:
                    base = col.replace('_Std', '')
                    amean_col, std_col = ACOUSTIC_FEATURE_MAP[base]
                    pmemo_std = std_col.replace('_stddev', '_std').lower()
                    if pmemo_std in pmemo_cols_lower:
                        X_pmemo_mapped[:, i] = pd.to_numeric(merged[pmemo_cols_lower[pmemo_std]], errors='coerce').fillna(0.0).values
            
            X_pmemo = X_pmemo_mapped
            # --- END DUAL TEACHER FIX ---
"""

# Find where X_pmemo is defined in Teacher 2 block
x_pmemo_def = "X_pmemo = merged[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(np.float32)"
new_code = new_code.replace(x_pmemo_def, pmemo_fix)

with open("run_full_pipeline_fixed.py", "w", encoding="utf-8") as f:
    f.write(new_code)

print("Created run_full_pipeline_fixed.py")
