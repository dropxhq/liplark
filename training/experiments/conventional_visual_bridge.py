"""Matched conventional Exp61 visual bridge (historical state-dict layout)."""
import torch
from torch import nn
from torch.nn import functional as F


class ConventionalVisualBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.inp = nn.Linear(768, 512)
        self.conv = nn.Conv1d(512, 512, 5, padding=2, groups=4)
        self.attn = nn.MultiheadAttention(512, 8, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 896))
        self.metrics = {}

    def forward(self, f):
        n = f.shape[1] * 4
        n = (n // 100) * 13 + (n % 100 + 7) // 8
        x = F.interpolate(self.inp(self.norm(f)).transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        i = torch.arange(n, device=x.device)
        mask = (i[:, None] - i[None, :]).abs() > 12
        x = x + self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]
        self.metrics = dict(frames=f.shape[1], count=n, memory=n)
        return self.out(x + self.ff(x))
