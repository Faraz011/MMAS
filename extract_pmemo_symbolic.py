"""Extract the 10 MMAS symbolic features for PMEmo chorus clips (per 0.5 s frame).

This is the fix for the dead PMEmo Branch B: the original pipeline never ran
Basic Pitch on PMEmo, leaving 8/10 symbolic features as zeros. Uses the same
mmas extractors as DEAM. Resumable via per-song parquet parts.

Output: pmemo_symbolic.csv  (musicId, frametime, Symbolic_* x10)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from mmas.features.symbolic.midi import get_midi, extract_note_density
from mmas.features.symbolic.harmonic import extract_harmonic_features
from mmas.features.symbolic.rhythm import extract_rhythm_features
from mmas.features.symbolic.melodic import extract_melodic_contour
from mmas.features.symbolic.chroma import extract_chroma_features

ROOT = Path("PMEmo2019/PMEmo2019")
PARTS = Path("pmemo_symbolic_parts")
PARTS.mkdir(exist_ok=True)

COLS = ["Symbolic_NoteD", "Symbolic_Harm_ModRatio", "Symbolic_Diss",
        "Symbolic_BeatEnt", "Symbolic_TempoVar", "Symbolic_PitchMean",
        "Symbolic_Slope", "Symbolic_Range", "Symbolic_MajorW", "Symbolic_KeyClarity"]

ann = pd.read_csv(ROOT / "annotations" / "dynamic_annotations.csv")
need = ann.groupby("musicId")["frameTime"].max()
print(f"{len(need)} songs to process")


def series_to_grid(vals, n):
    out = np.zeros(n, dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float32)
    k = min(len(vals), n)
    out[:k] = vals[:k]
    return out


t0 = time.time()
done = 0
for mid, max_ft in need.items():
    part = PARTS / f"{mid}.parquet"
    if part.exists():
        continue
    audio = ROOT / "chorus" / f"{mid}.mp3"
    if not audio.exists():
        print(f"  [WARN] missing audio {mid}", flush=True)
        continue
    n_frames = int(round(max_ft / 0.5)) + 1  # grid 0.0 .. max_ft
    try:
        midi = get_midi(str(audio))
        dens = series_to_grid(extract_note_density(str(audio)), n_frames)
        harm = extract_harmonic_features(midi)
        rhy = extract_rhythm_features(midi)
        mel = extract_melodic_contour(midi)
        chr_ = extract_chroma_features(str(audio))
        df = pd.DataFrame({
            "musicId": mid,
            "frametime": np.arange(n_frames) * 0.5,
            "Symbolic_NoteD": dens,
            "Symbolic_Harm_ModRatio": series_to_grid(harm.get("Symbolic_Harm_ModRatio", []), n_frames),
            "Symbolic_Diss": series_to_grid(harm.get("Symbolic_Diss", []), n_frames),
            "Symbolic_BeatEnt": series_to_grid(rhy.get("Symbolic_BeatEnt", []), n_frames),
            "Symbolic_TempoVar": series_to_grid(rhy.get("Symbolic_TempoVar", []), n_frames),
            "Symbolic_PitchMean": series_to_grid(mel.get("Symbolic_PitchMean", []), n_frames),
            "Symbolic_Slope": series_to_grid(mel.get("Symbolic_Slope", []), n_frames),
            "Symbolic_Range": series_to_grid(mel.get("Symbolic_Range", []), n_frames),
            "Symbolic_MajorW": series_to_grid(chr_.get("Symbolic_MajorW", []), n_frames),
            "Symbolic_KeyClarity": series_to_grid(chr_.get("Symbolic_KeyClarity", []), n_frames),
        })
        df.to_parquet(part)
    except Exception as e:
        print(f"  [WARN] song {mid} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
    done += 1
    if done % 25 == 0:
        print(f"  {done} new songs | {(time.time()-t0)/60:.1f} min "
              f"| {(time.time()-t0)/done:.1f} s/song", flush=True)

parts = sorted(PARTS.glob("*.parquet"), key=lambda p: int(p.stem))
full = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
full.to_csv("pmemo_symbolic.csv", index=False)
nz = (full[COLS] != 0).mean()
print(f"DONE: {full.musicId.nunique()} songs, {len(full)} frames "
      f"in {(time.time()-t0)/60:.1f} min")
print("non-zero fraction per feature:")
print(nz.round(3).to_string())
