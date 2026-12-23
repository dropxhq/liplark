"""Corpus CER for normalized Mandarin research transcripts."""
import argparse
import json
from pathlib import Path
import unicodedata


def normalize(text: str) -> str:
    """Use the same NFKC, whitespace and punctuation policy as research runs."""
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not (c.isspace() or unicodedata.category(c).startswith("P")))


def edit_distance(ref: str, hyp: str) -> int:
    previous = list(range(len(hyp) + 1))
    for i, left in enumerate(ref, 1):
        current = [i]
        for j, right in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def corpus_metrics(pairs):
    edits = chars = count = exact = empty_ref_nonempty = 0
    for raw_ref, raw_hyp in pairs:
        ref, hyp = normalize(raw_ref), normalize(raw_hyp)
        edits += edit_distance(ref, hyp)
        chars += len(ref)
        count += 1
        exact += ref == hyp
        empty_ref_nonempty += not ref and bool(hyp)
    return dict(clips=count, edits=edits, reference_chars=chars,
                cer_percent=100 * edits / chars if chars else None,
                exact=exact, empty_ref_nonempty=empty_ref_nonempty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="JSONL with explicit reference and prediction fields")
    parser.add_argument("--ref-key", default="ref")
    parser.add_argument("--hyp-key", default="pred")
    parser.add_argument("--condition", help="Evaluate only matching condition, e.g. real or still")
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f if line.strip())
        pairs = ((r[args.ref_key], r[args.hyp_key]) for r in rows
                 if args.condition is None or r.get("condition") == args.condition)
        print(json.dumps(corpus_metrics(pairs), ensure_ascii=False))


if __name__ == "__main__":
    main()
