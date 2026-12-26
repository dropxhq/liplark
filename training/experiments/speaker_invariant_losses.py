"""Training-only auxiliary losses for visual representation ablation 31.

No model weights or device initialized. These modules consume visual features;
they are not needed by the pure-video Qwen inference path.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):
        ctx.scale=scale
        return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):
        return -ctx.scale*grad,None


def reverse_gradient(x,scale):
    if not math.isfinite(scale) or scale<0:
        raise ValueError("gradient reversal scale must be finite and nonnegative")
    return _Reverse.apply(x,float(scale))


def masked_stats(features,valid,eps=1e-5):
    """Concatenate masked temporal population mean and standard deviation."""
    if features.ndim!=3 or valid.shape!=features.shape[:2] or valid.dtype!=torch.bool:
        raise ValueError("expected [B,T,D] and boolean [B,T]")
    if not bool(valid.any(dim=1).all()):
        raise ValueError("speaker supervision requires a real nonempty sequence")
    weights=valid.unsqueeze(-1)
    # torch.where avoids multiplying invalid padded NaNs by zero.
    x=torch.where(weights,features,torch.zeros_like(features))
    count=weights.sum(dim=1).to(x.dtype)
    mean=x.sum(dim=1)/count
    diff=torch.where(weights,x-mean.unsqueeze(1),torch.zeros_like(x))
    variance=diff.square().sum(dim=1)/count
    return torch.cat((mean,torch.sqrt(variance+eps)),dim=-1)


class SpeakerAdversary(nn.Module):
    """Anonymous train-set classes only; never used for personal recognition."""
    def __init__(self,dim=768,hidden=256,speakers=145):
        super().__init__()
        self.classifier=nn.Sequential(nn.Linear(2*dim,hidden),nn.ReLU(),nn.Linear(hidden,speakers))
    def forward(self,features,valid,scale):
        return self.classifier(reverse_gradient(masked_stats(features,valid),scale))


def frame_ce(logits,labels,valid,ignore_index=-100):
    """Use only reliable labelled frames, not padded/uncertain/silent intervals."""
    if logits.ndim!=3 or labels.shape!=logits.shape[:2] or valid.shape!=labels.shape or valid.dtype!=torch.bool:
        raise ValueError("frame CE shape/mask mismatch")
    if labels.dtype!=torch.long:
        raise ValueError("frame CE requires integer class ids")
    mask=valid & labels.ne(ignore_index)
    if not bool(mask.any()):
        # Slicing empty tensor gives differentiable zero even with masked NaNs.
        return logits[mask].sum(),0
    return F.cross_entropy(logits[mask],labels[mask]),int(mask.sum())
