"""Inference engine: raw audio -> per-frame emotion trajectory with uncertainty.

Loads the bundled joint DEAM+PMEmo model (validated: DEAM arousal r=.797,
PMEmo arousal r=.770 / valence r=.713 on unseen songs) and reproduces its
training-time feature pipeline for arbitrary audio:

  Branch A: MERT-v1-95M layer-7 embeddings, mean-pooled to the 0.5 s grid
  Branch B: 10 symbolic features (Basic Pitch MIDI + Krumhansl chroma)

Predictions come from overlapping 32-frame windows; the mean is the estimate
and the std across overlapping windows is the reported uncertainty.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..models.student.tcn import BranchTCN

FRAME_SEC = 0.5
MERT_FPS = 75
MERT_SR = 24000
CHUNK_SEC = 30

_BUNDLE_ENV = "MMAS_BUNDLE"
_BUNDLE_NAME = "mmas_tool_bundle.pt"


class _JointModel(nn.Module):
    """Same architecture as experiments/dynamic_joint.py (kept in sync)."""

    def __init__(self, a_dim, b_dim, hidden=64, heads=4, depth=3, dropout=0.15):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.cross = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, a, b):
        h_a, h_b = self.a_tcn(a), self.b_tcn(b)
        attn, _ = self.cross(h_a, h_b, h_b, need_weights=False)
        return self.head(self.fusion(torch.cat([h_a, attn, h_b], dim=-1)))


def _find_bundle(explicit: str | Path | None) -> Path:
    """Locate the model bundle.

    Resolution order: explicit path → $MMAS_BUNDLE → current dir → repo root →
    the copy packaged inside the installed `mmas` wheel. The packaged copy is
    the normal case for `pip install mmas`; the earlier candidates let a
    developer point at a freshly rebuilt bundle without reinstalling.
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get(_BUNDLE_ENV):
        candidates.append(Path(os.environ[_BUNDLE_ENV]))
    candidates.append(Path.cwd() / _BUNDLE_NAME)
    candidates.append(Path(__file__).resolve().parents[3] / _BUNDLE_NAME)  # repo root
    candidates.append(Path(__file__).resolve().parents[1] / _BUNDLE_NAME)  # inside package
    # Robust lookup for the packaged copy (zip-safe installs, unusual layouts).
    try:
        from importlib.resources import files
        packaged = files("mmas") / _BUNDLE_NAME
        if packaged.is_file():
            candidates.append(Path(str(packaged)))
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Model bundle '{_BUNDLE_NAME}' not found. Searched: "
        + ", ".join(str(c) for c in candidates)
        + f". Build it with build_tool_bundle.py or set ${_BUNDLE_ENV}."
    )


class MMASEngine:
    """Loads models once; call .analyze(audio) per song."""

    def __init__(self, bundle_path: str | Path | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bundle = torch.load(_find_bundle(bundle_path), map_location="cpu", weights_only=False)
        cfg = bundle["config"]
        self.config = cfg
        self.win, self.step = cfg["win"], cfg["step"]
        self.mert_layer = cfg["mert_layer"]
        self.symbolic_cols = cfg["symbolic_cols"]
        self.a_stats = (bundle["a_mean"].astype(np.float32), bundle["a_std"].astype(np.float32))
        self.b_stats = (bundle["b_mean"].astype(np.float32), bundle["b_std"].astype(np.float32))
        self.model = _JointModel(cfg["a_dim"], cfg["b_dim"], hidden=cfg["hidden"])
        self.model.load_state_dict(bundle["model_state"])
        self.model.to(self.device).eval()
        self._mert = None  # lazy: ~380 MB download on first ever use

    # ------------------------------------------------------------- features
    def _load_mert(self):
        if self._mert is None:
            import sys

            from transformers import AutoModel, Wav2Vec2FeatureExtractor
            name = self.config["mert_model"]
            # First use pulls ~380 MB from Hugging Face into the local HF cache;
            # subsequent runs load from disk. Tell the user so a long first-run
            # pause doesn't look like a hang. stderr keeps --json stdout clean.
            cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
            cached = cache_dir.glob(f"models--{name.replace('/', '--')}*")
            if not any(cached):
                print(f"[MMAS] Downloading acoustic model {name} (~380 MB, first run only) "
                      "from Hugging Face; this can take a few minutes...",
                      file=sys.stderr, flush=True)
            else:
                print(f"[MMAS] Loading acoustic model {name} from cache...",
                      file=sys.stderr, flush=True)
            model = AutoModel.from_pretrained(name, trust_remote_code=True)
            model.to(self.device).eval()
            fe = Wav2Vec2FeatureExtractor.from_pretrained(name, trust_remote_code=True)
            self._mert = (model, fe)
        return self._mert

    def mert_frames(self, wav: np.ndarray) -> np.ndarray:
        """[n_frames, 768] layer-L embeddings on the 0.5 s grid."""
        model, fe = self._load_mert()
        hs_chunks = []
        step = CHUNK_SEC * MERT_SR
        for s in range(0, len(wav), step):
            chunk = wav[s:s + step]
            if len(chunk) < MERT_SR:
                continue
            iv = fe(chunk, sampling_rate=MERT_SR, return_tensors="pt")["input_values"].to(self.device)
            with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=(self.device == "cuda")):
                out = model(input_values=iv, output_hidden_states=True)
            hs_chunks.append(out.hidden_states[self.mert_layer][0].float().cpu())
        hs = torch.cat(hs_chunks, dim=0)  # [T', 768] @ 75 fps
        n_frames = int(len(hs) / (MERT_FPS * FRAME_SEC))
        out = np.empty((n_frames, 768), dtype=np.float32)
        for k in range(n_frames):
            a, b = int(k * FRAME_SEC * MERT_FPS), int((k + 1) * FRAME_SEC * MERT_FPS)
            out[k] = hs[a:b].mean(dim=0).numpy()
        return out

    def symbolic_frames(self, audio_path: str, n_frames: int):
        """([n_frames, 10] features, midi_data) on the 0.5 s grid."""
        from ..features.symbolic.midi import get_midi, extract_note_density
        from ..features.symbolic.harmonic import extract_harmonic_features
        from ..features.symbolic.rhythm import extract_rhythm_features
        from ..features.symbolic.melodic import extract_melodic_contour
        from ..features.symbolic.chroma import extract_chroma_features

        def grid(vals):
            out = np.zeros(n_frames, dtype=np.float32)
            vals = np.asarray(vals, dtype=np.float32)
            out[:min(len(vals), n_frames)] = vals[:n_frames]
            return out

        midi = get_midi(str(audio_path))
        harm = extract_harmonic_features(midi)
        rhy = extract_rhythm_features(midi)
        mel = extract_melodic_contour(midi)
        chr_ = extract_chroma_features(str(audio_path))
        series = {
            "Symbolic_NoteD": grid(extract_note_density(str(audio_path))),
            "Symbolic_Harm_ModRatio": grid(harm.get("Symbolic_Harm_ModRatio", [])),
            "Symbolic_Diss": grid(harm.get("Symbolic_Diss", [])),
            "Symbolic_BeatEnt": grid(rhy.get("Symbolic_BeatEnt", [])),
            "Symbolic_TempoVar": grid(rhy.get("Symbolic_TempoVar", [])),
            "Symbolic_PitchMean": grid(mel.get("Symbolic_PitchMean", [])),
            "Symbolic_Slope": grid(mel.get("Symbolic_Slope", [])),
            "Symbolic_Range": grid(mel.get("Symbolic_Range", [])),
            "Symbolic_MajorW": grid(chr_.get("Symbolic_MajorW", [])),
            "Symbolic_KeyClarity": grid(chr_.get("Symbolic_KeyClarity", [])),
        }
        Xb = np.column_stack([series[c] for c in self.symbolic_cols])
        return Xb.astype(np.float32), series, midi

    # ------------------------------------------------------------ inference
    def predict(self, Xa: np.ndarray, Xb: np.ndarray):
        """Overlap-averaged windowed predictions.

        Returns (mean [n,3], std [n,3]) in the model's normalized space:
        Arousal/Valence in [0,1], Tension = A - V.
        """
        n = len(Xa)
        Xa_n = (Xa - self.a_stats[0]) / self.a_stats[1]
        Xb_n = (Xb - self.b_stats[0]) / self.b_stats[1]
        if n < self.win:  # short clip: single left-padded window
            pad = self.win - n
            Xa_n = np.vstack([np.repeat(Xa_n[:1], pad, axis=0), Xa_n])
            Xb_n = np.vstack([np.repeat(Xb_n[:1], pad, axis=0), Xb_n])
            starts = [0]
            eff_n = self.win
        else:
            starts = list(range(0, n - self.win + 1, self.step))
            if starts[-1] != n - self.win:
                starts.append(n - self.win)  # cover the tail
            eff_n = n
        preds_per_frame = [[] for _ in range(eff_n)]
        A = torch.from_numpy(Xa_n).to(self.device)
        B = torch.from_numpy(Xb_n).to(self.device)
        with torch.no_grad():
            for s0 in range(0, len(starts), 64):
                batch = starts[s0:s0 + 64]
                wa = torch.stack([A[s:s + self.win] for s in batch])
                wb = torch.stack([B[s:s + self.win] for s in batch])
                p = self.model(wa, wb).cpu().numpy()
                for bi, s in enumerate(batch):
                    for t in range(self.win):
                        preds_per_frame[s + t].append(p[bi, t])
        mean = np.array([np.mean(v, axis=0) for v in preds_per_frame])
        std = np.array([np.std(v, axis=0) if len(v) > 1 else np.zeros(3)
                        for v in preds_per_frame])
        if n < self.win:  # drop the padding
            mean, std = mean[-n:], std[-n:]
        return mean.astype(np.float32), std.astype(np.float32)

    # ------------------------------------------------------------- analyze
    def analyze(self, audio_path: str | Path) -> "MMASAnalysis":
        from .dissect import dissect_audio, global_descriptors
        from .result import MMASAnalysis
        import librosa

        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(str(audio_path))

        wav, _ = librosa.load(str(audio_path), sr=MERT_SR, mono=True)
        if len(wav) < 8 * MERT_SR:
            raise ValueError("Audio shorter than 8 s — too short for a meaningful analysis.")

        Xa = self.mert_frames(wav)
        n_frames = len(Xa)
        Xb, symbolic_series, midi = self.symbolic_frames(str(audio_path), n_frames)

        mean, std = self.predict(Xa, Xb)
        times = np.arange(n_frames) * FRAME_SEC
        emotions = pd.DataFrame({
            "time": times,
            "arousal": np.clip(mean[:, 0], 0, 1),
            "valence": np.clip(mean[:, 1], 0, 1),
            "tension": np.clip(mean[:, 2], -1, 1),
            "arousal_std": std[:, 0], "valence_std": std[:, 1], "tension_std": std[:, 2],
        })
        # 2.5 s smoothing (validated: improves per-song correlation)
        for c in ("arousal", "valence", "tension"):
            emotions[c] = emotions[c].rolling(5, center=True, min_periods=1).mean()

        musical = dissect_audio(wav, MERT_SR, symbolic_series, times)
        descriptors = global_descriptors(wav, MERT_SR, musical)
        return MMASAnalysis(audio_path=audio_path, emotions=emotions,
                            musical=musical, midi=midi,
                            engine_config=self.config, descriptors=descriptors)


_default_engine: MMASEngine | None = None


def analyze(audio_path: str | Path, bundle_path: str | Path | None = None) -> "MMASAnalysis":
    """One-call analysis: `from mmas.tool import analyze; analyze("song.mp3")`."""
    global _default_engine
    if _default_engine is None:
        _default_engine = MMASEngine(bundle_path=bundle_path)
    return _default_engine.analyze(audio_path)
