"""Ablation 29 smoke: frozen Qwen top-k with/without visual CTC prefix fusion.

This intentionally recomputes Qwen prefixes without a shared KV cache, as a
correctness reference. It is not the final latency benchmark implementation.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time
from .ctc_prefix_experiment import sha, prefix_guard
from .ctc_qwen_beam import ByteLevelTokens, search
from .ctc_prefix import IncrementalPrefixScorer
from .cer import normalize, edit_distance

BETAS=(0.0,0.1,0.3)
WIDTH=4
TOP_K=16
MAX_STEPS=96

def guard(run):
    return prefix_guard(run)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--data",type=Path,required=True)
    arg.add_argument("--run",type=Path,required=True)
    arg.add_argument("--full",action="store_true",help="evaluate the full immutable 647-sample manifest")
    args=arg.parse_args()
    data,run=args.data,args.run
    os.umask(0o077)
    guard(run)
    if os.getpriority(os.PRIO_PROCESS,0)<15 or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")!="0":
        raise RuntimeError("MPS with explicit no-fallback and nice>=15 required")
    root=data/"qwen-asr-vision"
    m=json.loads((run/"manifest.json").read_text())
    mh=sha(run/"manifest.json")
    qdir=root/"balanced-scale-8192-20261223"
    bridge_path=qdir/"control_final.pt"
    tok_path=root/"model/tokenizer.json"
    assert sha(bridge_path)==m["provenance"]["bridge_sha"]
    assert sha(tok_path)==m["provenance"]["qwen_tokenizer_sha"]
    # All visual posterior files must have completed the separate cache job.
    assert len(list((run/"ctc_logprobs").glob("*.pt")))==len(m["rows"])
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.backends.mps.is_available()
    device=torch.device("mps")
    spec=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py")
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    assert not any(x.requires_grad for x in q.model.parameters())
    guard(run)
    # Exact architecture and interpolation/attention mask of historical control.
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512)
            self.conv=nn.Conv1d(512,512,5,padding=2,groups=4)
            self.attn=nn.MultiheadAttention(512,8,batch_first=True)
            self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512))
            self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,x):
            n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2)
            x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
            return self.out(x+self.ff(x))
    bridge=Bridge()
    ck=torch.load(bridge_path,weights_only=True,map_location="cpu")
    assert ck["n"]==8704 and ck["name"]=="control"
    bridge.load_state_dict(ck["bridge"],strict=True);del ck
    assert sum(v.numel() for v in bridge.parameters())==3285888
    bridge.eval().requires_grad_(False).to(device)
    mapper=ByteLevelTokens(json.loads(tok_path.read_text()))
    char_ids={c:i for i,c in enumerate(m["chars"])}
    features=root/"warm2a-logit-kd-20261223/enhanced_features"
    results=run/("full" if args.full else "smoke");results.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in (x for x in m["rows"] if args.full or x["index"] in m["smoke"]):
            guard(run)
            dst=results/f'{r["index"]:04d}.json'
            if dst.exists():
                old=json.loads(dst.read_text())
                assert old["manifest_sha"]==mh and old["index"]==r["index"]
                assert old["config"]==dict(beta=list(BETAS),width=WIDTH,k=TOP_K,steps=MAX_STEPS)
                continue
            path=features/f'{r["index"]:04d}.pt'
            assert sha(path)==r["feature_sha"]
            f=torch.load(path,weights_only=True,map_location="cpu")
            assert f["index"]==r["index"] and f["f"].shape==(1,f["frames"],768)
            c=torch.load(run/"ctc_logprobs"/f'{r["index"]:04d}.pt',weights_only=True,map_location="cpu")
            assert c["index"]==r["index"] and c["manifest_sha"]==mh and c["feature_sha"]==r["feature_sha"]
            assert c["log_probs"].shape==(f["frames"],len(m["chars"]))
            scorer=IncrementalPrefixScorer(c["log_probs"].tolist())
            z=q.proj(bridge(f["f"].float().to(device)))
            # Native greedy is separate from beam; exact historical comparison.
            greedy,trunc=q.decode(z)
            assert normalize(greedy)==r["qwen_pred"],f"native greedy mismatch {r['index']}"
            context=torch.cat((q.pre,z,q.suf),dim=1)
            calls=0
            def topk(ids,k):
                nonlocal calls
                calls+=1
                if calls%8==0: guard(run)
                x=torch.cat((context,q.embed(list(ids))),dim=1) if ids else context
                out=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=1)
                lp=out.logits[0,-1].float().log_softmax(-1)
                values,indices=lp.topk(k)
                return list(zip(indices.tolist(),values.tolist()))
            predictions=[]
            for beta in BETAS:
                t=time.monotonic()
                b,stats=search(topk,mapper,scorer,char_ids,q.stop_ids,
                    beta=beta,beam_width=WIDTH,candidate_k=TOP_K,max_steps=MAX_STEPS)
                torch.mps.synchronize()
                # Final text is always the Qwen token sequence, not CTC output.
                pred=q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else ""
                if b and not b.pending:
                    assert normalize(pred)==normalize(b.text),"tokenizer decode mismatch"
                predictions.append(dict(beta=beta,pred=normalize(pred),tokens=list(b.tokens) if b else [],
                    finished=bool(b and b.finished),exhausted=b is None,
                    incomplete_utf8=bool(b and b.pending),stats=stats,seconds=time.monotonic()-t))
            # References are only read to score the finished predictions.
            for result in predictions:
                result["edits"]=edit_distance(r["ref"],result["pred"])
            record=dict(index=r["index"],id=r["id"],condition=r["condition"],tag=r["tag"],
                n=len(r["ref"]),native_greedy=normalize(greedy),native_truncated=trunc,
                manifest_sha=mh,config=dict(beta=list(BETAS),width=WIDTH,k=TOP_K,steps=MAX_STEPS),
                arms=predictions)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(record,ensure_ascii=False));tmp.replace(dst)
            print("verified smoke",r["index"],[(a["beta"],a["edits"],a["finished"]) for a in predictions],flush=True)
            guard(run)
            torch.mps.empty_cache()
    print("FULL DONE" if args.full else "SMOKE DONE",len(list(results.glob("*.json"))),flush=True)

if __name__=="__main__":main()
