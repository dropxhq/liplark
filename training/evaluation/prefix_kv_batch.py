"""Batch active beam continuations, retaining one bounded cache per depth.

The unbatched reference and ranking are unchanged. Each call indexes the
previous packed cache in live-beam order (including repeated parent rows).
This avoids mutated shared parent state and individual forwards.
"""
class BatchPrefixCache:
    def __init__(self, prefill, extend, topk):
        self.prefill, self.extend, self.topk = prefill, extend, topk
        self.depth = -1
        self.rows = {}
        self.cache = None

    def __call__(self, prefixes, k):
        prefixes = [tuple(p) for p in prefixes]
        if not prefixes or len(prefixes) != len(set(prefixes)):
            raise ValueError("expected unique live prefixes")
        if any(len(p) != self.depth+1 for p in prefixes):
            raise ValueError("prefix depths must advance exactly one step")
        if self.depth == -1:
            if prefixes != [()]:
                raise ValueError("first batch must be root")
            cache, logits = self.prefill()
        else:
            if not all(p[:-1] in self.rows for p in prefixes):
                raise ValueError("missing live parent row")
            cache, logits = self.extend(self.cache, [self.rows[p[:-1]] for p in prefixes],
                                        [p[-1] for p in prefixes])
        if len(logits) != len(prefixes):
            raise ValueError("batch logits row count changed")
        self.cache, self.rows = cache, {p:i for i,p in enumerate(prefixes)}
        self.depth += 1
        return {p:self.topk(p, logits[i], k) for i,p in enumerate(prefixes)}


def qwen_batch_provider(q, context, guard=lambda: None, audit=None, sample_memory=None, select_options=None):
    import torch
    from transformers import DynamicCache
    config = q.model.config.text_config
    if not all(x == "full_attention" for x in config.layer_types) or context.shape[0]!=1:
        raise ValueError("requires pinned full-attention Qwen, single context")
    calls = 0
    def forward(x, cache, offset):
        nonlocal calls
        calls += 1
        if calls%2 == 0:
            guard()
        if cache is not None and cache.get_seq_length() != offset:
            raise ValueError("packed cache length mismatch")
        positions = torch.arange(offset,offset+x.shape[1],device=x.device).unsqueeze(0).expand(x.shape[0],-1)
        out = q.model(inputs_embeds=x,cache=cache,position_ids=positions,use_cache=True,logits_to_keep=1)
        if out.cache is None or out.cache.get_seq_length()!=offset+x.shape[1]:
            raise ValueError("unexpected cache length")
        if sample_memory is not None:
            sample_memory()
        return out.cache,out.logits[:,-1,:].float()
    def extend(cache, indices, tokens):
        if not isinstance(cache,DynamicCache):
            raise ValueError("unexpected cache type")
        index=torch.tensor(indices,dtype=torch.long,device=context.device)
        kv=[]
        for keys,values,sliding in cache:
            if sliding is not None or keys is None or values is None:
                raise ValueError("unexpected cache layer")
            kv.append((keys.index_select(0,index),values.index_select(0,index),None))
        packed=DynamicCache(kv,config=config)
        if packed.get_seq_length()!=cache.get_seq_length():
            raise ValueError("packed copy length changed")
        if sample_memory is not None:
            sample_memory()
        # q.embed returns [1,N,D] for a token list; [N,1,D] is the live batch.
        x=q.embed(tokens).transpose(0,1).contiguous()
        if x.shape[0]!=len(tokens) or x.shape[1]!=1:
            raise ValueError("unexpected token embedding shape")
        return forward(x,packed,cache.get_seq_length())
    def topk(prefix,logits,k):
        if select_options is not None:
            return select_options(prefix,logits,k)
        values,indices=logits.log_softmax(-1).topk(k)
        options=list(zip(indices.tolist(),values.tolist()))
        if audit is not None:
            audit(prefix,logits,options)
        return options
    return BatchPrefixCache(lambda:forward(context,None,0),extend,topk)
