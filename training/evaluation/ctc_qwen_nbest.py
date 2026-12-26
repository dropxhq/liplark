"""Expose final surviving beam candidates without changing search ranking."""
import math
from .cer import normalize
from .ctc_prefix import fused_score
from .ctc_qwen_beam import Beam
def search_nbest(topk, mapper, scorer, char_ids, eos_ids, *, beta,
           beam_width=4, candidate_k=16, max_steps=96, length_penalty=0.0,
           max_zero_extensions=2, batch_topk=None):
    """topk(token_tuple, K) returns (token_id, full-vocab log P) pairs.

    Byte fragments are carried until UTF-8 is complete. Every actual unknown
    character consumes the native CTC <unk> label. Normalization can modify a
    previous character, in which case the CTC state is rebuilt. Invisible
    Unicode/punctuation cannot extend indefinitely. Return a trace of prunes
    and candidates; an exhausted or truncated search is not a valid EOS.
    """
    unk = char_ids["<unk>"]
    if beta < 0 or not math.isfinite(beta) or min(beam_width, candidate_k, max_steps) < 1:
        raise ValueError("invalid search parameters")
    if not math.isfinite(length_penalty) or length_penalty < 0 or max_zero_extensions < 0:
        raise ValueError("invalid length parameters")
    beams = [Beam((), "", b"", scorer.root)]
    counts = dict(invalid=0, pending_eos=0, invisible_limit=0, candidates=0, unknown=0, rebuilt=0)
    def rank(b):
        raw = fused_score(b.log_qwen, b.state, beta, eos=b.finished)
        return raw / max(1, len(b.tokens)) ** length_penalty
    for _ in range(max_steps):
        expanded = []
        # Optional batch provider only evaluates live beams once at this depth.
        # Retain stable, original expansion order and unchanged scores.
        live = [b.tokens for b in beams if not b.finished]
        batch_options = batch_topk(live, candidate_k) if batch_topk is not None and live else None
        if batch_options is not None and set(batch_options) != set(live):
            raise ValueError("batch provider omitted or added a live prefix")
        for b in beams:
            if b.finished:
                expanded.append(b)
                continue
            options = list(batch_options[b.tokens] if batch_options is not None else topk(b.tokens, candidate_k))
            if len(options) > candidate_k or len({t for t, _ in options}) != len(options):
                raise ValueError("topk provider violated candidate budget")
            for token, lp in options:
                if math.isnan(lp) or lp > 1e-5:
                    raise ValueError("expected full-vocabulary log probability")
                if lp == -math.inf:
                    continue
                counts["candidates"] += 1
                if token in eos_ids:
                    if b.pending:
                        counts["pending_eos"] += 1
                        continue
                    expanded.append(Beam(b.tokens, b.text, b.pending, b.state,
                                         b.log_qwen+lp, True, b.zero_extensions))
                    continue
                output = mapper.append(b.text, b.pending, token)
                if output is None:
                    counts["invalid"] += 1
                    continue
                text, pending = output
                normalized = normalize(text)
                labels = tuple(char_ids.get(c, unk) for c in normalized)
                prev = b.state.labels
                # Compare label sequences rather than raw token boundaries.
                if labels[:len(prev)] == prev:
                    new = labels[len(prev):]
                    state = scorer.append(b.state, new)
                else:
                    new = labels
                    state = scorer.append(scorer.root, labels)
                    counts["rebuilt"] += 1
                zeros = b.zero_extensions + 1 if normalized == normalize(b.text) else 0
                # An incomplete UTF-8 character can use at most three fragment
                # tokens. It is not an excuse for unbounded punctuation.
                if zeros > max_zero_extensions + (3 if pending else 0):
                    counts["invisible_limit"] += 1
                    continue
                counts["unknown"] += new.count(unk)
                expanded.append(Beam(b.tokens+(token,), text, pending, state,
                                     b.log_qwen+lp, False, zeros))
        if not expanded:
            return [], counts
        # Stable ties for reproducibility, including beta=0 impossible CTC.
        beams = sorted(expanded, key=lambda b: (-rank(b), b.tokens, not b.finished))[:beam_width]
        if all(b.finished for b in beams):
            break
    return beams, counts
