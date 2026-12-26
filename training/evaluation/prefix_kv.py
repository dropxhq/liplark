"""Bounded per-arm KV provider for the existing token beam search.

The reference search and scores are untouched. Only queried (surviving)
prefixes hold cache states, never the full candidate tree. The provider is
single-use per search arm. No model is imported or loaded here.
"""
class PrefixCache:
    def __init__(self, prefill, extend, fork, topk):
        self.prefill = prefill
        self.extend = extend
        self.fork = fork
        self.topk = topk
        self.depth = -1
        self.previous = {}
        self.current = {}

    def __call__(self, ids, k):
        ids = tuple(ids)
        depth = len(ids)
        if depth == self.depth + 1:
            self.previous, self.current = self.current, {}
            self.depth = depth
        elif depth != self.depth:
            raise ValueError("prefix calls must advance one beam depth at a time")
        if ids not in self.current:
            if not ids:
                result = self.prefill()
            else:
                if ids[:-1] not in self.previous:
                    raise ValueError("surviving prefix has no evaluated parent")
                parent, _ = self.previous[ids[:-1]]
                result = self.extend(self.fork(parent), ids[-1])
            self.current[ids] = result
        return self.topk(self.current[ids][1], k)


def qwen_provider(q, context, guard=lambda: None, audit=None, sample_memory=None):
    """Single-beam dynamic cache backend, for the pinned full-attention Qwen.

    Call within inference_mode; build a new provider per beta. The optional
    audit callback receives (prefix, full logits, top-k) for validation runs
    only. Do not include auditing/recomputation in latency measurements.
    """
    import torch
    from transformers import DynamicCache, __version__
    config = q.model.config.text_config
    if not all(x == "full_attention" for x in config.layer_types):
        raise ValueError("cache implementation only supports full attention")
    if context.shape[0] != 1:
        raise ValueError("single-beam provider expects batch one")
    calls = 0

    def forward(x, cache, offset):
        nonlocal calls
        calls += 1
        if calls % 8 == 0:
            guard()
        # No padding. Current Qwen generates an implicit causal attention
        # mask from the cache length; supply the equivalent absolute RoPE ids.
        if cache is not None and cache.get_seq_length() != offset:
            raise ValueError("cache length mismatch")
        positions = torch.arange(offset, offset + x.shape[1],
                                 device=x.device).unsqueeze(0)
        out = q.model(inputs_embeds=x, cache=cache, position_ids=positions,
                      use_cache=True, logits_to_keep=1)
        if out.cache is None or out.cache.get_seq_length() != offset + x.shape[1]:
            raise ValueError("unexpected Qwen cache length")
        if sample_memory is not None:
            sample_memory()
        return out.cache, out.logits[0, -1].float()

    def fork(cache):
        # Independent tensors for each child even with repeated parent indices.
        # The pinned model uses DynamicCache with full-attention layers only.
        if not isinstance(cache, DynamicCache):
            raise ValueError(f"unexpected cache type on transformers {__version__}")
        kv = []
        for keys, values, sliding in cache:
            if sliding is not None or keys is None or values is None:
                raise ValueError("unexpected cache layer")
            kv.append((keys.clone(), values.clone(), None))
        child = DynamicCache(kv, config=config)
        if child.get_seq_length() != cache.get_seq_length():
            raise ValueError("forked cache length changed")
        if sample_memory is not None:
            sample_memory()
        return child

    def topk(logits, k):
        values, indices = logits.log_softmax(-1).topk(k)
        return list(zip(indices.tolist(), values.tolist()))

    provider = PrefixCache(lambda: forward(context, None, 0),
                           lambda cache, token: forward(q.embed([token]), cache,
                                                        cache.get_seq_length()),
                           fork, topk)
    def call(ids, k):
        options = provider(ids, k)
        if audit is not None:
            audit(tuple(ids), provider.current[tuple(ids)][1], options)
        return options
    return call
