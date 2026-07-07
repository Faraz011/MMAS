"""MERT-v1-95M extraction for PMEmo chorus clips (all 13 layers, 0.5 s grid).

Same format as extract_mert_full.py but reads from the PMEmo chorus folder.
Output: mert_features_pmemo/shard_XXXX.npz with {musicId: [13, n_frames, 768]}.
"""

import time
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

SRC = Path("PMEmo2019/PMEmo2019/chorus")
OUT = Path("mert_features_pmemo")
SR, FPS, FRAME_SEC, CHUNK_SEC, SHARD = 24000, 75, 0.5, 30, 100

OUT.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {dev}")

model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(dev).eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)

mp3s = sorted(SRC.glob("*.mp3"), key=lambda p: int(p.stem))
print(f"{len(mp3s)} songs")


def extract_song(path):
    wav, _ = librosa.load(path, sr=SR, mono=True)
    hs_chunks = []
    step = CHUNK_SEC * SR
    for s in range(0, len(wav), step):
        chunk = wav[s:s + step]
        if len(chunk) < SR:
            continue
        iv = fe(chunk, sampling_rate=SR, return_tensors="pt")["input_values"].to(dev)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=(dev == "cuda")):
            out = model(input_values=iv, output_hidden_states=True)
        hs_chunks.append(torch.stack(out.hidden_states, dim=0)[:, 0].float().cpu())
    hs = torch.cat(hs_chunks, dim=1)
    n_frames = int(hs.shape[1] / (FPS * FRAME_SEC))
    per_frame = np.empty((13, n_frames, 768), dtype=np.float16)
    for k in range(n_frames):
        a, b = int(k * FRAME_SEC * FPS), int((k + 1) * FRAME_SEC * FPS)
        per_frame[:, k] = hs[:, a:b].mean(dim=1).numpy().astype(np.float16)
    return per_frame


t0 = time.time()
shard_data, done = {}, 0
existing = {p.name for p in OUT.glob("shard_*.npz")}
for i, path in enumerate(mp3s):
    shard_file = f"shard_{i // SHARD:04d}.npz"
    if shard_file in existing:
        continue
    try:
        shard_data[path.stem] = extract_song(path)
    except Exception as e:
        print(f"  [WARN] {path.stem} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
    done += 1
    if (i + 1) % SHARD == 0 or i == len(mp3s) - 1:
        np.savez(OUT / shard_file, **shard_data)
        print(f"  saved {shard_file} | {i+1}/{len(mp3s)} | {(time.time()-t0)/60:.1f} min",
              flush=True)
        shard_data = {}
print(f"DONE in {(time.time()-t0)/60:.1f} min")
