"""Model-independent Qwen-token beam search with optional CTC prefix score.

Only the caller's Qwen top-k candidates may extend a hypothesis. Both control
and fusion use identical tokenizer, admissibility, length and EOS rules.
"""
from dataclasses import dataclass
import codecs
import math
from .cer import normalize
from .ctc_prefix import PrefixState, fused_score


def bytelevel_inverse():
    # The reversible GPT ByteLevel alphabet used by the local Qwen BPE.
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class ByteLevelTokens:
    def __init__(self, tokenizer_json):
        model = tokenizer_json["model"]
        if model["type"] != "BPE" or tokenizer_json["decoder"]["type"] != "ByteLevel":
            raise ValueError("unsupported tokenizer")
        inverse = bytelevel_inverse()
        special = {x["id"] for x in tokenizer_json["added_tokens"]}
        self.tokens = {
            i: bytes(inverse[c] for c in t)
            for t, i in model["vocab"].items()
            if i not in special
        }

    def append(self, text, pending, token):
        raw = self.tokens.get(token)
        if raw is None:
            return None
        try:
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            new = decoder.decode(pending + raw, final=False)
        except UnicodeDecodeError:
            return None
        return text + new, decoder.getstate()[0]


@dataclass(frozen=True)
class Beam:
    tokens: tuple
    text: str
    pending: bytes
    state: PrefixState
    log_qwen: float = 0.0
    finished: bool = False
    zero_extensions: int = 0


def repeated_character_excess(text, allowed=3):
    """Count normalized complete characters beyond allowed identical run length."""
    last = None
    run = excess = 0
    for ch in normalize(text):
        run = run + 1 if ch == last else 1
        excess += int(run > allowed)
        last = ch
    return excess


def search(topk, mapper, scorer, char_ids, eos_ids, *, beta,
           beam_width=4, candidate_k=16, max_steps=96, length_penalty=0.0,
           max_zero_extensions=2, batch_topk=None, repetition_penalty=0.0):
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
    if not math.isfinite(repetition_penalty) or repetition_penalty < 0:
        raise ValueError("invalid repetition penalty")
    beams = [Beam((), "", b"", scorer.root)]
    counts = dict(invalid=0, pending_eos=0, invisible_limit=0, candidates=0, unknown=0, rebuilt=0)
    def rank(b):
        raw = fused_score(b.log_qwen, b.state, beta, eos=b.finished)
        if repetition_penalty:
            raw -= repetition_penalty * repeated_character_excess(b.text)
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
            return None, counts
        # Stable ties for reproducibility, including beta=0 impossible CTC.
        beams = sorted(expanded, key=lambda b: (-rank(b), b.tokens, not b.finished))[:beam_width]
        if all(b.finished for b in beams):
            break
    best = beams[0]
    return best, counts
