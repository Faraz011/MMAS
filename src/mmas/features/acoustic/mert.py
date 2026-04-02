"""MERT frozen acoustic encoder (Branch A primary)."""

import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModel
import librosa

# Disable strict torch version checking for CVE-2025-32434 workaround
# The check enforces torch>=2.6, but we can use weights_only=False to bypass with PyTorch 2.5.1
os.environ['TRANSFORMERS_CACHE'] = str(os.path.expanduser('~/.cache/huggingface/transformers'))

MERT_MODEL_NAME = 'm-a-p/MERT-v1-95M'
MERT_STEP_SECONDS = 0.5
MERT_N_COMPONENTS = 32

_MERT_CACHE = {'extractor': None, 'model': None, 'device': None}


def get_mert_encoder(model_name=MERT_MODEL_NAME):
    """Get cached MERT encoder instance."""
    if _MERT_CACHE['model'] is not None:
        return _MERT_CACHE['extractor'], _MERT_CACHE['model'], _MERT_CACHE['device']
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    extractor = AutoFeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
    # Use safetensors=True to bypass CVE-2025-32434 torch.load version check (PyTorch 2.5.1)
    # Per error message: "This version restriction does not apply when loading files with safetensors"
    try:
        model = AutoModel.from_pretrained(
            model_name, 
            trust_remote_code=True,
            use_safetensors=True  # Use safetensors format to bypass torch version check
        )
    except Exception:
        # Fallback if safetensors not available for this model
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    
    model.eval().to(device)
    
    _MERT_CACHE['extractor'] = extractor
    _MERT_CACHE['model'] = model
    _MERT_CACHE['device'] = device
    print(f'MERT loaded on {device}: {model_name}')
    return extractor, model, device


def _interp_matrix_to_times(x, src_t, dst_t):
    """Interpolate matrix to target times."""
    out = np.zeros((len(dst_t), x.shape[1]), dtype=np.float32)
    for j in range(x.shape[1]):
        out[:, j] = np.interp(dst_t, src_t, x[:, j])
    return out


def load_acoustic_mert(
    audio_file,
    step=MERT_STEP_SECONDS,
    n_components=MERT_N_COMPONENTS,
    target_sr=24000,
):
    """
    Extract frozen MERT embeddings per 0.5s frame.
    
    Returns DataFrame with MERT_Emb_XX columns + MERT_Emb_Norm + MERT_Emb_Delta.
    """
    try:
        y, sr = librosa.load(audio_file, sr=target_sr, mono=True)
        if len(y) == 0:
            return None
        
        extractor, model, device = get_mert_encoder()
        inputs = extractor(y, sampling_rate=target_sr, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        h = outputs.last_hidden_state.squeeze(0).detach().cpu().numpy()  # [T, D]
        if h.ndim != 2 or h.shape[0] < 2:
            return None
        
        d = h.shape[1]
        idx = np.linspace(0, d - 1, min(n_components, d), dtype=int)
        h_sel = h[:, idx]
        
        duration = len(y) / float(target_sr)
        src_t = np.linspace(0.0, duration, num=h_sel.shape[0], endpoint=False)
        dst_t = np.arange(0.0, duration, step)
        if len(dst_t) == 0:
            return None
        
        h_res = _interp_matrix_to_times(h_sel, src_t, dst_t)
        emb_norm = np.linalg.norm(h_res, axis=1)
        emb_delta = np.r_[0.0, np.linalg.norm(np.diff(h_res, axis=0), axis=1)]
        
        out = {f'MERT_Emb_{i+1:02d}': h_res[:, i] for i in range(h_res.shape[1])}
        out['MERT_Emb_Norm'] = emb_norm
        out['MERT_Emb_Delta'] = emb_delta
        
        out_df = pd.DataFrame(out)
        print(f'Branch A (MERT): shape={out_df.shape}')
        return out_df
    
    except Exception as e:
        print(f'ERROR loading MERT: {e}')
        return None
