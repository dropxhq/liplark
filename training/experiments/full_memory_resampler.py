"""Learned content-dependent, multi-head visual slot resampling before temporal bridge.

Uniform interpolation is the exact zero-query anchor. Attention correction is
learned from the original, uncompressed frame memory, before temporal conv.
Local and global arms have equal parameters and relative bias, differing in
hard memory access only. Inference has no reference/audio inputs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class FullMemoryResampler(nn.Module):
    def __init__(self,mode):
        super().__init__();assert mode in ("L","G")
        self.mode=mode;self.query=nn.Linear(512,128,bias=False);self.key=nn.Linear(512,128,bias=False)
        nn.init.zeros_(self.query.weight);self.metrics={}
    def forward(self,y,anchor,enabled=True):
        if not enabled:return anchor
        t=y.shape[1];n=anchor.shape[1];assert y.shape==(1,t,512) and anchor.shape==(1,n,512)
        # Identical positional prior across modes; local arm restricts support.
        pos=(torch.arange(n,device=y.device,dtype=y.dtype)+.5)*t/n-.5
        dist=torch.arange(t,device=y.device,dtype=y.dtype)[None,:]-pos[:,None]
        prior=-.5*(dist/max(8.,.15*t)).square()
        if self.mode=="L":prior=prior.masked_fill(dist.abs()>16,-torch.inf)
        q=self.query(anchor).reshape(1,n,4,32).transpose(1,2)
        k=self.key(y).reshape(1,t,4,32).transpose(1,2)
        scores=(q@k.transpose(-1,-2))/math.sqrt(32)
        base=prior[None,None].softmax(-1);attn=(scores+prior[None,None]).softmax(-1)
        v=y.reshape(1,t,4,128).transpose(1,2)
        delta=((attn-base)@v).transpose(1,2).reshape(1,n,512)
        if not self.training:
            self.metrics=dict(far_mass=float((attn.detach()*(dist.abs()>16)[None,None]).sum(-1).mean()),far_base=float((base.detach()*(dist.abs()>16)[None,None]).sum(-1).mean()),relative_delta=float(delta.detach().norm()/anchor.detach().norm().clamp_min(1e-6)))
        return anchor+delta
