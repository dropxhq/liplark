"""Bounded CTC-supported Qwen token proposals, ranked using exact prefix masses.

Only complete, normalized single-character Qwen tokens are proposed; actual
Qwen full-vocabulary log probabilities are retained and the beam scorer is
unchanged. No references or target lengths enter this calculation.
"""
import numpy as np
from .cer import normalize

def single_tokens(mapper,char_ids):
    labels={}
    for tok, raw in mapper.tokens.items():
        try:c=raw.decode("utf-8")
        except UnicodeDecodeError:continue
        if len(c)==1 and normalize(c)==c and char_ids.get(c,0)>0:
            labels[char_ids[c]]=tok
    return dict(sorted(labels.items()))

def next_masses(prob,state):
    """P(collapsed path starts with prefix+label), scaled by common constant."""
    blank=np.asarray(state.blank_end[:-1],dtype=np.float64)
    end=np.asarray(state.label_end[:-1],dtype=np.float64)
    prev=np.logaddexp(blank,end)
    scale=np.max(prev)
    if not np.isfinite(scale):return np.zeros(prob.shape[1])
    mass=np.exp(prev-scale)@prob
    if state.labels:
        last=state.labels[-1]
        mass[last]=np.exp(blank-scale)@prob[:,last]
    mass[0]=0.
    return mass

class CTCProposals:
    def __init__(self,mapper,scorer,char_ids,lp,extra=8,base=16):
        self.mapper,self.scorer,self.char_ids=mapper,scorer,char_ids
        self.tokens=single_tokens(mapper,char_ids)
        self.prob=np.exp(np.asarray(lp,dtype=np.float64))
        self.extra,self.base=extra,base
        self.depth=0;self.prev={};self.curr={():("",b"",scorer.root)}
        self.added=0;self.calls=0
    def state(self,p):
        if len(p)>self.depth:
            assert len(p)==self.depth+1
            self.prev,self.curr=self.curr,{}
            self.depth=len(p)
        if p in self.curr:return self.curr[p]
        text,pending,state=self.prev[p[:-1]]
        out=self.mapper.append(text,pending,p[-1]);assert out is not None
        text,pending=out
        labels=tuple(self.char_ids.get(c,self.char_ids["<unk>"]) for c in normalize(text))
        st=self.scorer.append(state,labels[len(state.labels):]) if labels[:len(state.labels)]==state.labels else self.scorer.append(self.scorer.root,labels)
        self.curr[p]=(text,pending,st)
        return self.curr[p]
    def __call__(self,p,logits,k):
        assert k==self.base+self.extra
        logp=logits.log_softmax(-1)
        values,ids=logp.topk(self.base)
        options=list(zip(ids.tolist(),values.tolist()));seen=set(ids.tolist())
        _,pending,state=self.state(p);self.calls+=1
        if pending:return options
        masses=next_masses(self.prob,state)
        labels=sorted(self.tokens,key=lambda c:(-masses[c],c))
        chosen=[]
        for c in labels:
            tok=self.tokens[c]
            if masses[c]<=0:break
            if tok in seen:continue
            chosen.append(tok);seen.add(tok)
            if len(chosen)==self.extra:break
        if chosen:
            options.extend(zip(chosen,logp[chosen].tolist()));self.added+=len(chosen)
        return options
