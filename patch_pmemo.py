import sys
import re

with open("run_full_pipeline.py", "r", encoding="utf-8") as f:
    code = f.read()

# We need to replace the section from "\n[8b] Training Teacher2 on PMEmo data..." 
# to the start of "import torch" right before "teacher2_model, teacher2_losses... = train_teacher_network("
start_marker = '    print("\\n[8b] Training Teacher2 on PMEmo data...")'
end_marker = "            teacher2_model, teacher2_losses, teacher2_preds = train_teacher_network("

start_idx = code.find(start_marker)
end_idx = code.find(end_marker)

if start_idx == -1 or end_idx == -1:
    print("Could not find markers.")
    sys.exit(1)

pmemo_code = """    print("\\n[8b] Training Teacher2 on PMEmo data... (Iterating over all songs like DEAM)")

    teacher2_model = None
    teacher2_losses = None
    teacher2_preds = None

    pmemo_cache_file = workspace / "pmemo_full_dataset_cache.pkl"

    if pmemo_df is not None:
        if 'musicId' not in pmemo_df.columns and 'song_id' in pmemo_df.columns:
            pmemo_df = pmemo_df.rename(columns={'song_id': 'musicId'})

        pmemo_songs = pmemo_df['musicId'].dropna().unique().tolist()
        if scope.test_mode:
            pmemo_songs = pmemo_songs[:10]
            
        print(f"  - Preparing to process {len(pmemo_songs)} songs from PMEmo2019...")

        import pickle
        fused_dfs_pmemo = []
        target_dfs_pmemo = []

        if pmemo_cache_file.exists():
            print(f"  [*] Loading pre-extracted PMEmo dataset from {pmemo_cache_file}...")
            with open(pmemo_cache_file, "rb") as f:
                cache_data = pickle.load(f)
                pmemo_fused_df = cache_data['fused_df'].fillna(0)
                pmemo_target_df = cache_data['target_df'].fillna(0)
        else:
            pmemo_audio_dir = workspace / "PMEmo2019" / "PMEmo2019" / "chorus"
            if not pmemo_audio_dir.exists():
                pmemo_audio_dir = workspace / "PMEmo2019" / "chorus"

            from mmas.features.acoustic.mert import load_acoustic_mert
            from mmas.features.acoustic.opensmile import load_acoustic_opensmile
            from mmas.features.acoustic.mfcc import extract_mfcc_features
            from mmas.features.symbolic.midi import extract_note_density
            from mmas.features.symbolic.harmonic import get_midi, extract_harmonic_features
            from mmas.features.symbolic.rhythm import extract_rhythm_features
            from mmas.features.symbolic.melodic import extract_melodic_contour
            from mmas.features.symbolic.chroma import extract_chroma_features
            
            # Use fused_df columns to align PMEmo exactly with DEAM
            student_cols = fused_df.columns.tolist()

            for song_id in pmemo_songs:
                test_audio = None
                if pmemo_audio_dir.exists():
                    song_mp3 = pmemo_audio_dir / f"{song_id}.mp3"
                    song_wav = pmemo_audio_dir / f"{song_id}.wav"
                    if song_mp3.exists(): test_audio = str(song_mp3)
                    elif song_wav.exists(): test_audio = str(song_wav)

                # --- Acoustic ---
                if test_audio and Path(test_audio).exists():
                    try:
                        mert_features = load_acoustic_mert(test_audio)
                        if mert_features is None: raise ValueError("MERT None")
                    except Exception:
                        mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                    
                    try:
                        opensmile_features = load_acoustic_opensmile(song_id, workspace / "PMEmo2019" / "PMEmo2019" / "features" / "features" if (workspace / "PMEmo2019" / "PMEmo2019" / "features" / "features").exists() else workspace / "PMEmo2019" / "PMEmo2019" / "features")
                        if opensmile_features is None: raise ValueError("OS None")
                    except Exception:
                        opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                    
                    try:
                        mfcc_features = extract_mfcc_features(test_audio)
                        if mfcc_features is None: raise ValueError("MFCC None")
                    except Exception:
                        mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})
                else:
                    mert_features = pd.DataFrame(np.zeros((100, 26)), columns=[f"MERT_Emb_{i:02d}" for i in range(1, 25)] + ["MERT_Emb_Norm", "MERT_Emb_Delta"])
                    opensmile_features = pd.DataFrame(np.zeros((100, 25)), columns=[f"Acoustic_OS_{i}" for i in range(25)])
                    mfcc_features = pd.DataFrame({'Acoustic_MFCC_Delta': np.zeros(100), 'Vocal_Presence': np.zeros(100)})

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
                            if harmonic is not None: symbolic_df = pd.concat([symbolic_df, harmonic], axis=1)
                            rhythm = extract_rhythm_features(midi_data)
                            if rhythm is not None: symbolic_df = pd.concat([symbolic_df, rhythm], axis=1)
                            melodic = extract_melodic_contour(midi_data)
                            if melodic is not None: symbolic_df = pd.concat([symbolic_df, melodic], axis=1)
                    except: pass
                    
                    try:
                        chroma = extract_chroma_features(test_audio)
                        if chroma is not None: symbolic_df = pd.concat([symbolic_df, chroma], axis=1)
                    except: pass
                else:
                    symbolic_df = pd.DataFrame({'Symbolic_NoteD': np.zeros(mlen)})

                sym_cols = ['Symbolic_NoteD', 'Symbolic_Harm_ModRatio', 'Symbolic_Diss', 'Symbolic_BeatEnt', 'Symbolic_TempoVar', 'Symbolic_PitchMean', 'Symbolic_Slope', 'Symbolic_Range', 'Symbolic_MajorW', 'Symbolic_KeyClarity']
                for c in sym_cols:
                    if c not in symbolic_df.columns:
                        symbolic_df[c] = 0.0
                symbolic_df = symbolic_df[sym_cols]

                mlen = min(len(acoustic_df), len(symbolic_df))
                cur_fused = pd.concat([acoustic_df.iloc[:mlen].reset_index(drop=True), symbolic_df.iloc[:mlen].reset_index(drop=True)], axis=1)
                
                # Align to exact columns of student dataset
                for sc in student_cols:
                    if sc not in cur_fused.columns:
                        cur_fused[sc] = 0.0
                cur_fused = cur_fused[student_cols]

                # --- Targets ---
                pmemo_song = pmemo_df[pmemo_df['musicId'] == song_id].copy()
                cur_target = None
                if not pmemo_song.empty:
                    pmemo_song = pmemo_song.sort_values('frameTime')
                    a_col = 'Arousal(std)' if 'Arousal(std)' in pmemo_song.columns else ('Arousal' if 'Arousal' in pmemo_song.columns else None)
                    v_col = 'Valence(std)' if 'Valence(std)' in pmemo_song.columns else ('Valence' if 'Valence' in pmemo_song.columns else None)
                    if a_col and v_col:
                        arousal_vals = pd.to_numeric(pmemo_song[a_col], errors='coerce').dropna().values
                        valence_vals = pd.to_numeric(pmemo_song[v_col], errors='coerce').dropna().values
                        
                        # In PMEmo, annotations often start at 15s. The frames might need alignment
                        start_time_sec = float(pmemo_song['frameTime'].iloc[0]) if 'frameTime' in pmemo_song.columns else 15.0
                        start_frame = max(0, int(round(start_time_sec / 0.5)))
                        
                        f_len = min(len(cur_fused) - start_frame, len(arousal_vals), len(valence_vals))
                        if f_len > 0:
                            cur_fused = cur_fused.iloc[start_frame:start_frame+f_len].reset_index(drop=True)
                            cur_target = pd.DataFrame({
                                'Song_ID': [song_id] * f_len,
                                'Frame_Index': range(f_len),
                                'Arousal': arousal_vals[:f_len],
                                'Valence': valence_vals[:f_len],
                            })
                            cur_target = standardize_av_tension(cur_target)
                
                if cur_target is not None and len(cur_target) > 0 and len(cur_fused) > 0:
                    fused_dfs_pmemo.append(cur_fused)
                    target_dfs_pmemo.append(cur_target)
                    sys.stdout.write(f"\\r  [OK] Processed PMEmo {song_id} ({len(fused_dfs_pmemo)}/{len(pmemo_songs)})")
            
            print()
            if fused_dfs_pmemo:
                pmemo_fused_df = pd.concat(fused_dfs_pmemo, axis=0).reset_index(drop=True).fillna(0)
                pmemo_target_df = pd.concat(target_dfs_pmemo, axis=0).reset_index(drop=True).fillna(0)
                pmemo_target_df['Tension'] = pmemo_target_df['Tension'].fillna(0)
                
                with open(pmemo_cache_file, "wb") as f:
                    pickle.dump({'fused_df': pmemo_fused_df, 'target_df': pmemo_target_df}, f)
            else:
                pmemo_fused_df = pd.DataFrame(columns=student_cols)
                pmemo_target_df = pd.DataFrame(columns=['Arousal', 'Valence', 'Tension'])

        if len(pmemo_fused_df) >= 50:
            X_pmemo = pmemo_fused_df.values.astype(np.float32)
            y_dict_pmemo = {
                'Arousal': pmemo_target_df['Arousal'].values,
                'Valence': pmemo_target_df['Valence'].values,
                'Tension': pmemo_target_df['Tension'].values,
            }
            groups_pmemo = pmemo_target_df['Song_ID'].values

            pmemo_teacher_input_dim = X_pmemo.shape[1]
            pmemo_train_samples = X_pmemo.shape[0]

            print(f"  - PMEmo samples: {pmemo_train_samples}")
            print(f"  - PMEmo songs: {len(np.unique(groups_pmemo))}")
            print(f"  - PMEmo input dim: {pmemo_teacher_input_dim}")

            import torch
            teacher2_model, teacher2_losses, teacher2_preds = train_teacher_network(
"""

new_code = code[:start_idx] + pmemo_code + code[end_idx + len("            teacher2_model, teacher2_losses, teacher2_preds = train_teacher_network("):]

with open("run_full_pipeline.py", "w", encoding="utf-8") as f:
    f.write(new_code)
print("Updated run_full_pipeline.py for PMEmo!")
