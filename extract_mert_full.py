"""Full MERT-v1-95M feature extraction for DEAM (all 13 layers, 768-dim).

Reads mp3s directly from the DEAM zip, runs the frozen MERT encoder on GPU,
mean-pools hidden states to the 0.5 s frame grid used by the MMAS features,
and stores float16 arrays sharded by song id (resumable).

Output: mert_features/shard_XXXX.npz with {song_id: [13, n_frames, 768]}.
"""

import io
import time
import zipfile
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

ZIP = "deam-mediaeval-dataset-emotional-analysis-in-music.zip"
OUT = Path("mert_features")
SR = 24000
FPS = 75            # MERT conv frontend: stride 320 @ 24 kHz
FRAME_SEC = 0.5
CHUNK_SEC = 30
SHARD = 100

OUT.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {dev}")

model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(dev).eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)

z = zipfile.ZipFile(ZIP)
mp3s = sorted([n for n in z.namelist() if n.lower().endswith(".mp3")],
              key=lambda n: int(Path(n).stem))
print(f"{len(mp3s)} songs")


def extract_song(name):
    wav, _ = librosa.load(io.BytesIO(z.read(name)), sr=SR, mono=True)
    hs_chunks = []
    step = CHUNK_SEC * SR
    for s in range(0, len(wav), step):
        chunk = wav[s:s + step]
        if len(chunk) < SR:  # skip sub-second tail
            continue
        inputs = fe(chunk, sampling_rate=SR, return_tensors="pt")
        iv = inputs["input_values"].to(dev)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=(dev == "cuda")):
            out = model(input_values=iv, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)[:, 0]  # [13, T', 768]
        hs_chunks.append(hs.float().cpu())
    hs = torch.cat(hs_chunks, dim=1)                       # [13, T_total, 768]
    n_frames = int(hs.shape[1] / (FPS * FRAME_SEC))
    per_frame = np.empty((13, n_frames, 768), dtype=np.float16)
    for k in range(n_frames):
        a, b = int(k * FRAME_SEC * FPS), int((k + 1) * FRAME_SEC * FPS)
        per_frame[:, k] = hs[:, a:b].mean(dim=1).numpy().astype(np.float16)
    return per_frame


t0 = time.time()
shard_data, shard_no, done = {}, 0, 0
existing = {p.name for p in OUT.glob("shard_*.npz")}

for i, name in enumerate(mp3s):
    shard_no = i // SHARD
    shard_file = f"shard_{shard_no:04d}.npz"
    if shard_file in existing:
        continue
    sid = Path(name).stem
    try:
        shard_data[sid] = extract_song(name)
    except Exception as e:
        print(f"  [WARN] song {sid} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
    done += 1
    if (i + 1) % SHARD == 0 or i == len(mp3s) - 1:
        np.savez(OUT / shard_file, **shard_data)
        el = time.time() - t0
        print(f"  saved {shard_file} ({len(shard_data)} songs) | {i+1}/{len(mp3s)} "
              f"| {el/60:.1f} min | {el/max(done,1):.2f} s/song", flush=True)
        shard_data = {}

print(f"DONE in {(time.time()-t0)/60:.1f} min")
