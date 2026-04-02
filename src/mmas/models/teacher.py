"""Teacher model for knowledge distillation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd


class TeacherMLP(nn.Module):
    """Simple teacher network: acoustic features -> Arousal/Valence."""
    
    def __init__(self, in_dim, hidden=128, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
    
    def forward(self, x):
        return self.net(x)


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


def train_teacher_on_dataset(
    df: pd.DataFrame,
    mert_cols,
    dataset_name: str,
    cfg: dict,
):
    """
    Train teacher on a single dataset.
    
    Args:
        df: DataFrame with features, targets, and 'Dataset' + 'Split' columns.
        mert_cols: List of acoustic feature column names.
        dataset_name: Name of dataset (DEAM, PMEmo, EmoMusic).
        cfg: Config dict with 'teacher_hidden', 'teacher_lr', 'teacher_epochs', etc.
        
    Returns:
        TeacherMLP model or None if dataset has no data.
    """
    sub = df[df['Dataset'] == dataset_name].copy()
    if len(sub) == 0:
        print(f'[Teacher {dataset_name}] skipped (no rows).')
        return None
    
    tr = sub[sub['Split'] == 'train']
    va = sub[sub['Split'] == 'val']
    if len(tr) == 0 or len(va) == 0:
        print(f'[Teacher {dataset_name}] skipped (train/val empty).')
        return None
    
    xtr = tr[mert_cols].values.astype(np.float32)
    ytr = tr[['Arousal', 'Valence']].values.astype(np.float32)
    xva = va[mert_cols].values.astype(np.float32)
    yva = va[['Arousal', 'Valence']].values.astype(np.float32)
    
    model = TeacherMLP(in_dim=len(mert_cols), hidden=cfg['teacher_hidden']).to(cfg['device'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['teacher_lr'])
    
    best_val = np.inf
    best_state = None
    
    for ep in range(cfg['teacher_epochs']):
        model.train()
        for bi in iter_minibatch(len(xtr), cfg['batch_size'], shuffle=True, seed=cfg['seed'] + ep):
            xb = to_tensor(xtr[bi], cfg['device'])
            yb = to_tensor(ytr[bi], cfg['device'])
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        
        model.eval()
        with torch.no_grad():
            pv = model(to_tensor(xva, cfg['device']))
            val_mse = F.mse_loss(pv, to_tensor(yva, cfg['device'])).item()
        
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    
    print(f'[Teacher {dataset_name}] best_val_mse={best_val:.5f}')
    return model
