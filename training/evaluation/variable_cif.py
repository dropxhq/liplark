"""Positive bounded CIF-style mass, variable count from video only."""
import torch
def base_count(t):
    n=t*4
    return (n//100)*13+(n%100+7)//8
def integrate(y,density,n):
    """Weighted overlap of frame mass and successive unit bins."""
    assert y.shape[0]==1 and density.shape==(y.shape[1],) and n>=1
    mass=density/density.sum()*n
    edges=torch.cat((mass.new_zeros(1),mass.cumsum(0)))
    bins=torch.arange(n,device=y.device,dtype=y.dtype)
    weights=(torch.minimum(edges[1:,None],bins[None,:]+1)-torch.maximum(edges[:-1,None],bins[None,:])).clamp_min(0)
    weights=weights/weights.sum(dim=0,keepdim=True).clamp_min(1e-7)
    return weights.T.unsqueeze(0)@y
def quantity(density,n):
    return density.mean()*n
def count(density,n):
    return max(1, min(round(n*1.35),max(round(n*.65),int(round(float(quantity(density.detach(),n)))))))
