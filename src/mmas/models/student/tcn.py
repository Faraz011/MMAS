"""Temporal Convolutional Network architectures for student model."""

import torch
import torch.nn as nn


class TCNBlock(nn.Module):
    """Single TCN block with residual connection."""
    
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.norm2 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        residual = x
        x = self.drop(self.act(self.norm1(self.conv1(x))))
        x = self.drop(self.act(self.norm2(self.conv2(x))))
        return x + residual


class BranchTCN(nn.Module):
    """TCN encoder for a single branch (acoustic or symbolic)."""
    
    def __init__(self, in_dim, hidden=64, depth=3, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hidden, kernel_size=1)
        blocks = [
            TCNBlock(hidden, kernel_size=3, dilation=2**i, dropout=dropout)
            for i in range(depth)
        ]
        self.blocks = nn.Sequential(*blocks)
    
    def forward(self, x):
        x = x.transpose(1, 2)  # [B, T, F] -> [B, F, T]
        x = self.in_proj(x)
        x = self.blocks(x)
        return x.transpose(1, 2)  # [B, F, T] -> [B, T, F]


class TCNCrossAttentionStudent(nn.Module):
    """
    Student model with cross-attention fusion.
    
    Two TCN encoders (acoustic and symbolic) + cross-attention layer + domain conditioning.
    """

    def __init__(self, a_dim, b_dim, hidden=128, heads=4, depth=3, dropout=0.1):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        
        # Domain conditioning embedding (0=DEAM, 1=PMEmo)
        self.domain_embedding = nn.Embedding(2, hidden)
        
        self.cross = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3 + hidden, hidden),  # added +hidden for domain emb
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),  # Arousal, Valence, Tension
        )

    def forward(self, a, b, domain_ids=None, return_attn=False):
        if domain_ids is None:
            domain_ids = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)

        if a.ndim == 2:
            a = a.unsqueeze(1)
        if b.ndim == 2:
            b = b.unsqueeze(1)

        h_a = self.a_tcn(a)
        h_b = self.b_tcn(b)

        attn_out, attn_weights = self.cross(
            query=h_a,
            key=h_b,
            value=h_b,
            need_weights=True,
            average_attn_weights=False,
        )

        # Average pool across time dimension
        fused = torch.cat([h_a, attn_out, h_b], dim=-1)
        fused = fused.mean(dim=1)
        
        # Inject domain representation
        dom_emb = self.domain_embedding(domain_ids)
        fused = torch.cat([fused, dom_emb], dim=-1)
        
        fused = self.fusion(fused)
        pred = self.head(fused)

        if return_attn:
            return pred, attn_weights
        return pred


class AcousticOnlyTCNStudent(nn.Module):
    """Student with acoustic (Branch A) only."""
    
    def __init__(self, a_dim, hidden=128, depth=3, dropout=0.1):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )
    
    def forward(self, a):
        if a.ndim == 2:
            a = a.unsqueeze(1)
        h = self.a_tcn(a).mean(dim=1)
        return self.head(h)


class ConcatTCNStudent(nn.Module):
    """Student with concatenation instead of cross-attention."""
    
    def __init__(self, a_dim, b_dim, hidden=128, depth=3, dropout=0.1):
        super().__init__()
        self.a_tcn = BranchTCN(a_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.b_tcn = BranchTCN(b_dim, hidden=hidden, depth=depth, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )
    
    def forward(self, a, b):
        if a.ndim == 2:
            a = a.unsqueeze(1)
        if b.ndim == 2:
            b = b.unsqueeze(1)
        ha = self.a_tcn(a).mean(dim=1)
        hb = self.b_tcn(b).mean(dim=1)
        return self.head(torch.cat([ha, hb], dim=-1))
