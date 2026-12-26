"""Reference CTC prefix and complete-sequence marginal scores in log space.

This module is an offline mathematical check, not a production decoder.
A beam score must use prefix mass before EOS and exact mass at EOS.
"""
import math

NEG = -math.inf


def logadd(*values):
    high = max(values, default=NEG)
    if high == NEG:
        return NEG
    return high + math.log(sum(math.exp(v - high) for v in values))


def prefix_scores(log_probs, prefix, blank=0):
    """Return (log P(collapsed path starts with prefix), log P(collapsed path == prefix)).

    log_probs is a sequence of normalized log-probability rows [T,V].
    prefix is a sequence of nonblank CTC vocabulary indices.
    Paths with a repeated label need an intervening blank to create two labels.
    """
    prefix = tuple(prefix)
    if any(x == blank or x < 0 for x in prefix):
        raise ValueError("prefix must consist of nonblank CTC labels")
    n = len(prefix)
    b, e = [0.0] + [NEG] * n, [NEG] * (n + 1)
    seen = NEG if n else 0.0
    for row in log_probs:
        if not 0 <= blank < len(row) or any(x >= len(row) for x in prefix):
            raise ValueError("invalid vocabulary index")
        if abs(logadd(*row)) > 1e-5:
            raise ValueError("rows must be normalized log probabilities")
        nb, ne = [NEG] * (n + 1), [NEG] * (n + 1)
        for k in range(n + 1):
            nb[k] = logadd(b[k], e[k]) + row[blank]
            if k:
                char = prefix[k - 1]
                arrival = logadd(b[k - 1], e[k - 1] if k > 1 and prefix[k - 2] != char else NEG)
                arrival += row[char]
                ne[k] = logadd(e[k] + row[char], arrival)
                if k == n:
                    # Once the target prefix first appears, all future paths
                    # are accepted, so its mass is conserved under future rows.
                    seen = logadd(seen, arrival)
        b, e = nb, ne
    return seen, logadd(b[n], e[n])


from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PrefixState:
    """Exact-prefix DP over all frame endpoints plus absorbing prefix mass."""
    owner: object
    labels: tuple[int, ...]
    blank_end: tuple[float, ...]
    label_end: tuple[float, ...]
    log_prefix: float

    @property
    def log_exact(self):
        return logadd(self.blank_end[-1], self.label_end[-1])


class IncrementalPrefixScorer:
    """Score a CTC label extension in O(T) time using its parent beam state.

    Validate the vocabulary matrix once. Only retained beam states need be
    stored: callers can discard candidate states after each pruning step.
    This is pure CPU numerical code, independent of the underlying model.
    """
    def __init__(self, log_probs, blank=0):
        self.rows = tuple(tuple(float(v) for v in row) for row in log_probs)
        self.blank = blank
        self.vocab = len(self.rows[0]) if self.rows else 0
        if blank < 0 or (self.rows and blank >= self.vocab):
            raise ValueError("invalid blank index")
        for r in self.rows:
            if len(r) != self.vocab or any(math.isnan(x) or x > 1e-5 for x in r):
                raise ValueError("invalid log-probability matrix")
            if abs(logadd(*r)) > 1e-5:
                raise ValueError("rows must be normalized log probabilities")
        self._owner = object()
        b = [0.0]
        for r in self.rows:
            b.append(b[-1] + r[blank])
        self.root = PrefixState(self._owner, (), tuple(b), (NEG,) * len(b), 0.0)

    def extend(self, state, label):
        if state.owner is not self._owner:
            raise ValueError("state belongs to another scorer")
        if label < 0 or label == self.blank or (self.rows and label >= self.vocab):
            raise ValueError("invalid nonblank label")
        b, e = [NEG], [NEG]
        mass = NEG
        repeated = bool(state.labels and state.labels[-1] == label)
        for t, row in enumerate(self.rows):
            prev = state.blank_end[t]
            if not repeated:
                prev = logadd(prev, state.label_end[t])
            arrive = prev + row[label]
            mass = logadd(mass, arrive)
            b.append(logadd(b[-1], e[-1]) + row[self.blank])
            e.append(logadd(e[-1] + row[label], arrive))
        return PrefixState(self._owner, state.labels + (label,), tuple(b), tuple(e), mass)

    def append(self, state, labels):
        """A single Qwen token may correspond to multiple CTC characters."""
        if state.owner is not self._owner:
            raise ValueError("state belongs to another scorer")
        for label in labels:
            state = self.extend(state, label)
        return state


def fused_score(log_qwen, state, beta, *, eos=False):
    """Rank a Qwen hypothesis without double-counting absolute prefix mass."""
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    # Explicit zero branch: 0 * -inf is NaN and would corrupt the control.
    if beta == 0:
        return log_qwen
    ctc = state.log_exact if eos else state.log_prefix
    return log_qwen + beta * ctc
