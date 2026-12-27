"""Positive monotonic CIF count, common frozen count estimator and matched memories."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class Count(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(769),nn.Linear(769,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,f,nonblank):
        return .125+.75*torch.sigmoid(self.net(torch.cat((f,nonblank),-1)).squeeze(-1))

def position(p,d):
    freq=torch.exp(torch.arange(0,d,2,device=p.device,dtype=p.dtype)*(-math.log(10000.)/d))
    x=p.unsqueeze(-1)*freq
    return torch.stack((x.sin(),x.cos()),-1).flatten(-2)

def integrate(y,alpha):
    """Mass-conserving monotonic interval overlap; positive mass; no reference length."""
    assert y.ndim==3 and y.shape[0]==1 and alpha.shape==y.shape[:2]
    count=max(1,min(y.shape[1],int(alpha.sum().detach().round().item())))
    mass=alpha[0]*count/alpha.sum().clamp_min(1e-6)
    end=mass.cumsum(0);start=end-mass
    left=torch.arange(count,device=y.device,dtype=y.dtype)[:,None]
    weights=(torch.minimum(end[None,:],left+1)-torch.maximum(start[None,:],left)).clamp_min(0)
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
    anchor=weights@y[0]
    centers=(weights@torch.arange(y.shape[1],device=y.device,dtype=y.dtype))
    return anchor.unsqueeze(0),centers,weights

class CIFQueryBridge(nn.Module):
    def __init__(self,mode,count,weight,bias):
        super().__init__();assert mode in ("A","B")
        self.mode=mode;self.count=count.requires_grad_(False);self.register_buffer("ctc_weight",weight,persistent=False);self.register_buffer("ctc_bias",bias,persistent=False)
        self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        self.cross=nn.MultiheadAttention(512,8,batch_first=True);self.qnorm=nn.LayerNorm(512);self.knorm=nn.LayerNorm(512)
        self.metrics={}
    def forward(self,f):
        with torch.no_grad():
            nb=1-F.linear(f,self.ctc_weight,self.ctc_bias).softmax(-1)[...,:1]
            alpha=self.count(f,nb)
        y=self.inp(self.norm(f));query,centers,w=integrate(y,alpha)
        framepos=torch.arange(y.shape[1],device=y.device,dtype=y.dtype)
        raw=self.knorm(y+position(framepos,512)[None])
        memory=raw if self.mode=="B" else (w@raw[0]).unsqueeze(0)
        delta=self.cross(self.qnorm(query+position(centers,512)[None]),memory,memory,need_weights=False)[0]
        x=query+delta;n=x.shape[1]
        self.metrics=dict(count=n,frames=y.shape[1],memory=memory.shape[1],relative_delta=float(delta.detach().norm()/query.detach().norm().clamp_min(1e-6)),mass=float(alpha.sum()))
        x=x+self.conv(x.transpose(1,2)).transpose(1,2);i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
        x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
