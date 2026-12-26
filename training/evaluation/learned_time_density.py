"""Learn bounded monotonic latent timeline; output length remains fixed."""
import torch
from torch import nn
from torch.nn import functional as F

class TimeDensity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f):
        return (.7*self.net(f).squeeze(0).squeeze(-1).tanh()).exp()

def resample(y,density,n):
    """Inversion of a piecewise-linear CDF; gradients through cell boundaries."""
    t=y.shape[1]
    assert y.shape[0]==1 and density.shape==(t,) and n>=1
    cdf=torch.cat((density.new_zeros(1),density.cumsum(0)))/density.sum()
    q=(torch.arange(n,device=y.device,dtype=torch.float32)+.5)/n
    # Search only selects a discrete interval. Differentiation through the
    # selected CDF cell endpoints and interpolation weights is retained.
    ix=(torch.searchsorted(cdf.detach().cpu(),q.detach().cpu(),right=True)-1).clamp(0,t-1).to(y.device)
    lo_cdf=cdf.index_select(0,ix);hi_cdf=cdf.index_select(0,ix+1)
    pos=(ix.float()+(q-lo_cdf)/(hi_cdf-lo_cdf).clamp_min(1e-8)-.5).clamp(0,t-1)
    lo=pos.floor().long();hi=(lo+1).clamp(max=t-1)
    w=(pos-lo).view(1,n,1)
    return y.index_select(1,lo)*(1-w)+y.index_select(1,hi)*w

def adaptive_interpolate(y,density,n):
    uniform=F.interpolate(y.transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2)
    # Cancel floating point differences between explicit and native interpolation
    # so a zero-initialized head reproduces the historical control exactly.
    return uniform+(resample(y,density,n)-resample(y,torch.ones_like(density),n))
