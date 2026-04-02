"""Knowledge distillation training for student model."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from .tcn import TCNCrossAttentionStudent


def iter_minibatch(n, batch_size, shuffle=True, seed=42):
    """Iterate over minibatches."""
    idx = np.arange(n)
    if shuffle:
        rs = np.random.RandomState(seed)
        rs.shuffle(idx)
    for s in range(0, n, batch_size):
        yield idx[s:s + batch_size]


def to_tensor(x, device):
    """Convert numpy to torch tensor."""
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=device)


def build_distill_windows(df, mert_cols, symbolic_cols, target_cols=('Arousal', 'Valence', 'Tension'), teacher_cols=None, window=16, step=1):
    """
    Build sequential windows for TCN training.
    
    Returns tuples of (xa, xb, y) or (xa, xb, y, t) if teacher_cols provided.
    """
    xa_list, xb_list, y_list, t_list = [], [], [], []
    
    for sid, g in df.groupby('Song_ID', sort=True):
        g = g.reset_index(drop=True)
        xa = g[mert_cols].values.astype(np.float32)
        xb = g[symbolic_cols].values.astype(np.float32)
        y = g[list(target_cols)].values.astype(np.float32)
        t = g[list(teacher_cols)].values.astype(np.float32) if teacher_cols is not None else None
        
        if len(g) < window:
            continue
        
        for start in range(0, len(g) - window + 1, step):
            end = start + window
            xa_list.append(xa[start:end])
            xb_list.append(xb[start:end])
            y_list.append(y[end - 1])
            if t is not None:
                t_list.append(t[end - 1])
    
    xa_out = np.asarray(xa_list, dtype=np.float32)
    xb_out = np.asarray(xb_list, dtype=np.float32)
    y_out = np.asarray(y_list, dtype=np.float32)
    
    if teacher_cols is None:
        return xa_out, xb_out, y_out
    
    t_out = np.asarray(t_list, dtype=np.float32)
    return xa_out, xb_out, y_out, t_out


def train_student_with_kd(
    tr_df,
    va_df,
    mert_cols,
    symbolic_cols,
    cfg,
    teacher_a_col='Teacher_A_MeanLogit',
    teacher_v_col='Teacher_V_MeanLogit',
    target_cols=('Arousal', 'Valence', 'Tension'),
):
    """
    Train student with knowledge distillation.
    
    Args:
        tr_df, va_df: Training and validation DataFrames.
        mert_cols: Acoustic feature columns.
        symbolic_cols: Symbolic feature columns.
        cfg: Config dict.
        teacher_a_col, teacher_v_col: Teacher soft logit columns.
        target_cols: Target tuple.
        
    Returns:
        dict with 'model', 'window', 'step', 'target_cols'.
    """
    window = int(cfg.get('student_window', 16))
    step = int(cfg.get('student_step', 1))
    device = cfg['device']
    
    xA_tr, xB_tr, y_tr, t_tr = build_distill_windows(
        tr_df, mert_cols, symbolic_cols,
        target_cols=target_cols,
        teacher_cols=(teacher_a_col, teacher_v_col),
        window=window,
        step=step,
    )
    xA_va, xB_va, y_va, _ = build_distill_windows(
        va_df, mert_cols, symbolic_cols,
        target_cols=target_cols,
        teacher_cols=(teacher_a_col, teacher_v_col),
        window=window,
        step=step,
    )
    
    if len(y_tr) == 0 or len(y_va) == 0:
        raise RuntimeError('Not enough sequence windows.')
    
    model = TCNCrossAttentionStudent(
        a_dim=len(mert_cols),
        b_dim=len(symbolic_cols),
        hidden=cfg.get('student_hidden', 128),
        heads=cfg.get('student_heads', 4),
        depth=cfg.get('student_tcn_depth', 3),
        dropout=cfg.get('student_dropout', 0.1),
    ).to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get('student_lr', 1e-3))
    temp = cfg.get('temperature', 2.0)
    alpha_kl = cfg.get('kl_weight', 0.35)
    epochs = cfg.get('student_epochs', 35)
    bs = cfg.get('batch_size', 256)
    
    best_val = np.inf
    best_state = None
    
    for ep in range(epochs):
        model.train()
        for bi in iter_minibatch(len(xA_tr), bs, shuffle=True, seed=cfg['seed'] + 100 + ep):
            a = to_tensor(xA_tr[bi], device)
            b = to_tensor(xB_tr[bi], device)
            y = to_tensor(y_tr[bi], device)
            t = to_tensor(t_tr[bi], device)
            
            pred = model(a, b)
            mse_hard = F.mse_loss(pred, y)
            student_av = pred[:, :2]
            kl = F.kl_div(
                F.log_softmax(student_av / temp, dim=-1),
                F.softmax(t / temp, dim=-1),
                reduction='batchmean',
            ) * (temp * temp)
            
            loss = (1.0 - alpha_kl) * mse_hard + alpha_kl * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        
        model.eval()
        with torch.no_grad():
            pv = model(to_tensor(xA_va, device), to_tensor(xB_va, device))
            val_mse = F.mse_loss(pv, to_tensor(y_va, device)).item()
        
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    
    print(f'[Student TCN+CrossAttn] best_val_mse={best_val:.5f}')
    
    return {
        'model': model,
        'window': window,
        'step': step,
        'target_cols': list(target_cols),
    }


def predict_student_bundle(bundle, df, mert_cols, symbolic_cols, cfg):
    """Generate predictions from a trained student bundle."""
    model = bundle['model']
    window = bundle['window']
    step = bundle['step']
    target_cols = bundle['target_cols']
    device = cfg['device']
    
    xA, xB, y = build_distill_windows(
        df, mert_cols, symbolic_cols,
        target_cols=target_cols,
        teacher_cols=None,
        window=window,
        step=step,
    )
    
    if len(y) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    
    with torch.no_grad():
        yp = model(to_tensor(xA, device), to_tensor(xB, device)).detach().cpu().numpy()
    
    return y, yp
