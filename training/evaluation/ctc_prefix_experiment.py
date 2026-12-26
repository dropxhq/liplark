"""Prepare matched evaluation and cache native CTC posteriors for ablation 29.

prepare is CPU metadata-only, cache loads only the native CTC linear layer and
already extracted enhanced visual features. No audio, training, or model fallback.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from .cer import normalize, edit_distance
from training.experiments.paired_visual_ctc import resource_snapshot, evaluate_guard

def prefix_guard(run):
    raw=os.environ.get('LIPLARK_PREFIX_SWAP_BASELINE')
    return evaluate_guard(resource_snapshot(run),tuple(json.loads(raw)) if raw else None)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def key(row):
    return row["id"], row["tag"], row["condition"]

def unique(rows):
    out = {key(r): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate evaluation key")
    return out

def atomic_json(path, data):
    s = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if path.exists():
        if path.read_text() != s:
            raise ValueError(f"immutable manifest changed: {path.name}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(s)
        tmp.replace(path)

def prepare(data, run):
    root = data / "qwen-asr-vision"
    qdir = root / "balanced-scale-8192-20261223"
    cdir = root / "ctc-scale-attn-20261223"
    features = root / "warm2a-logit-kd-20261223/enhanced_features"
    m = [r for r in json.loads((qdir/"initial_manifest.json").read_text()) if r["split"]=="val"]
    p = json.loads((root/"pinyin-multitask-20261223/manifest.json").read_text())["eval"]
    q = unique(read_jsonl(qdir/"control_eval.jsonl"))
    c = unique(read_jsonl(cdir/"new_eval.jsonl"))
    orig, other = unique(m), unique(p)
    assert len(orig)==len(other)==len(q)==len(c)==647 and orig.keys()==other.keys()==q.keys()==c.keys()
    assert Counter(r["condition"] for r in m)==dict(real=495, shuffled=88, still=64)
    chars = ["<blank>", *dict.fromkeys(x.split()[0] for x in
        (data/"cnvsrc2025-source/VSR/datamodule/char_units.txt").read_text().splitlines() if x.strip()), "<eos>"]
    assert len(chars)==len(set(chars)) and "<unk>" in chars
    rows = []
    # Strict mapping by ID/tag/condition, not index (CTC and Qwen indices differ).
    for r in m:
        k=key(r); ref=normalize(r["ref"])
        assert ref==normalize(other[k]["ref"]) and len(ref)==q[k]["n"]==c[k]["n"]
        assert r["index"]==q[k]["index"] and other[k]["index"]==c[k]["index"]
        assert edit_distance(ref,normalize(q[k]["pred"]))==q[k]["edits"]
        assert edit_distance(ref,normalize(c[k]["pred"]))==c[k]["char_edits"]
        path=features/f'{r["index"]:04d}.pt'
        assert path.is_file()
        rows.append(dict(index=r["index"],id=r["id"],tag=r["tag"],condition=r["condition"],
                         feature_sha=sha(path),ctc_pred=c[k]["pred"],ref=ref,qwen_pred=q[k]["pred"]))
    real=[r for r in rows if r["condition"]=="real"]
    assert sum(len(r["ref"]) for r in real)==19730
    speakers={}
    for r in real:
        speakers.setdefault(r["id"].split("_")[0],r["index"])
    assert len(speakers)==11
    # Deterministic, score-independent sanity set: first real per speaker plus
    # first two shuffled and still entries. Not an independent holdout.
    smoke=list(speakers.values())
    for cond in ("shuffled","still"):
        smoke.extend([r["index"] for r in rows if r["condition"]==cond][:2])
    provenance=dict(native_checkpoint_sha=sha(data/"cnvsrc2025-multi.pth"),
        enhanced_checkpoint_sha=sha(cdir/"new_final.pt"),bridge_sha=sha(qdir/"control_final.pt"),
        extraction_script_sha=sha(root/"warm2a-logit-kd-20261223/extract.py"),
        qwen_tokenizer_sha=sha(root/"model/tokenizer.json"))
    atomic_json(run/"manifest.json",dict(rows=rows,chars=chars,provenance=provenance,smoke=smoke))
    print(json.dumps(dict(rows=len(rows),speakers=len(speakers),smoke=len(smoke),
                          manifest_sha=sha(run/"manifest.json"))),flush=True)

def cache(data, run):
    # Deliberate CPU evaluation of this tiny linear head (historical reference
    # was CPU too); do not load anything at all until ordinary guard passes.
    prefix_guard(run)
    if os.getpriority(os.PRIO_PROCESS,0)<15:
        raise RuntimeError("launch at nice>=15")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root=data/"qwen-asr-vision"
    m=json.loads((run/"manifest.json").read_text())
    mh=sha(run/"manifest.json")
    checkpoint=data/"cnvsrc2025-multi.pth"
    assert sha(checkpoint)==m["provenance"]["native_checkpoint_sha"]
    state=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    # Only materialize the historical native head, not its entire encoder.
    weight=state["ctc.ctc_lo.weight"].clone().float()
    bias=state["ctc.ctc_lo.bias"].clone().float()
    del state
    assert weight.shape==(len(m["chars"]),768) and bias.shape==(len(m["chars"]),)
    out=run/"ctc_logprobs";out.mkdir(exist_ok=True)
    features=root/"warm2a-logit-kd-20261223/enhanced_features"
    for i,r in enumerate(m["rows"]):
        if i%4==0:
            prefix_guard(run)
        path=features/f'{r["index"]:04d}.pt'
        assert sha(path)==r["feature_sha"]
        dst=out/f'{r["index"]:04d}.pt'
        if dst.exists():
            record=torch.load(dst,map_location="cpu",weights_only=True)
        else:
            f=torch.load(path,map_location="cpu",weights_only=True)
            assert f["index"]==r["index"] and f["f"].shape==(1,f["frames"],768)
            with torch.inference_mode():
                logits=torch.nn.functional.linear(f["f"].float(),weight,bias)[0]
                lp=logits.double().log_softmax(-1).float()
            record=dict(index=r["index"],manifest_sha=mh,feature_sha=r["feature_sha"],log_probs=lp)
        lp=record["log_probs"]
        assert record["manifest_sha"]==mh and record["index"]==r["index"] and record["feature_sha"]==r["feature_sha"]
        assert lp.ndim==2 and lp.shape[1]==len(m["chars"]) and lp.dtype==torch.float32 and torch.isfinite(lp).all()
        err=lp.double().logsumexp(-1).abs().max().item()
        assert err<=1e-5, f"posterior normalization error {err} at {r['index']}"
        ids=lp.argmax(-1).unique_consecutive().tolist()
        pred=normalize("".join(m["chars"][j] for j in ids if 0<j<len(m["chars"])-1)
                       .replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
        # Fail closed on any mismatch before fusion; historical CTC uses same
        # native linear weights and enhanced encoder as the Qwen bridge.
        if pred!=r["ctc_pred"]:
            raise RuntimeError(f"historical greedy CTC mismatch at index {r['index']}")
        if not dst.exists():
            tmp=dst.with_suffix(".tmp");torch.save(record,tmp);tmp.replace(dst)
        if i%16==0: print(f"verified {i+1}/{len(m['rows'])}",flush=True)
    print("CTC CACHE VERIFIED",len(m["rows"]),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--phase",choices=("prepare","cache"),required=True)
    args=p.parse_args()
    os.umask(0o077)
    args.run.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"cache":cache}[args.phase](args.data,args.run)

if __name__=="__main__": main()
