"""Right-padded genuine variable-length bridge batch with exact valid-token masks."""
import torch
from torch import nn
from torch.nn import functional as F
from training.experiments.conventional_visual_bridge import ConventionalVisualBridge

class BatchedVisualBridge(ConventionalVisualBridge):
    def forward_batch(self,features):
        assert features and all(f.ndim==3 and f.shape[0]==1 and f.shape[2]==768 for f in features)
        # Per-clip temporal interpolation is length-dependent and must occur before padding.
        xs=[]
        for f in features:
            n=f.shape[1]*4
            n=(n//100)*13+(n%100+7)//8
            xs.append(F.interpolate(self.inp(self.norm(f)).transpose(1,2),size=n,mode="linear",align_corners=False)[0].transpose(0,1))
        lens=torch.tensor([x.shape[0] for x in xs],device=xs[0].device)
        x=nn.utils.rnn.pad_sequence(xs,batch_first=True)
        n=x.shape[1]
        i=torch.arange(n,device=x.device)
        valid=i[None,:]<lens[:,None]
        # Pad interpolation outputs with exact zeros before convolution.
        x=x+self.conv(x.transpose(1,2)).transpose(1,2)
        # A valid query sees exactly the same local band of valid keys as its
        # singleton counterpart. Padded queries get one safe key to avoid NaNs.
        mask=((i[:,None]-i[None,:]).abs()>12)[None,:,:] | ~valid[:,None,:]
        mask=torch.where(valid[:,:,None],mask,(i[None,None,:]!=0))
        mask=mask[:,None,:,:].expand(-1,self.attn.num_heads,-1,-1).reshape(-1,n,n)
        x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
        x=self.out(x+self.ff(x))
        return [x[j:j+1,:int(l)] for j,l in enumerate(lens.tolist())]

def padded_contexts(contexts,target_lengths):
    """Right padded embeddings, position IDs, and packed final target positions."""
    assert contexts and len(contexts)==len(target_lengths)
    lengths=[c.shape[1] for c in contexts]
    assert all(c.ndim==3 and c.shape[0]==1 and 1<=t<=n for c,t,n in zip(contexts,target_lengths,lengths))
    x=nn.utils.rnn.pad_sequence([c[0] for c in contexts],batch_first=True)
    n=x.shape[1]
    seq=torch.arange(n,device=x.device)
    mask=(seq[None,:]<torch.tensor(lengths,device=x.device)[:,None]).long()
    pos=seq[None,:].expand(len(contexts),-1)
    row=torch.cat([torch.full((t,),j,device=x.device,dtype=torch.long) for j,t in enumerate(target_lengths)])
    col=torch.cat([torch.arange(n-t,n,device=x.device) for n,t in zip(lengths,target_lengths)])
    return x,mask,pos,row,col

def packed_qwen_logits(q,contexts,target_lengths):
    embed,mask,pos,row,col=padded_contexts(contexts,target_lengths)
    out=q.model.model.language_model(inputs_embeds=embed,attention_mask=mask,position_ids=pos,use_cache=False)
    # Do not materialize the full padded sequence × vocabulary logits.
    packed=q.model.lm_head(out.last_hidden_state[row,col]).float()
    return list(packed.split(target_lengths,dim=0))
