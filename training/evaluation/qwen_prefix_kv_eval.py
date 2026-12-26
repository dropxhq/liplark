"""Ablation 30 single-beam KV validation, never changes ablation 29.
Three passes: historical no-cache replay, timed KV, KV audited against
full-vocabulary reference logits. Results written under a separate run.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time
import resource
from .ctc_prefix_experiment import sha
from .ctc_qwen_beam import ByteLevelTokens, search
from .ctc_prefix import IncrementalPrefixScorer
from .cer import normalize, edit_distance
from .prefix_kv import qwen_provider
from .prefix_kv_batch import qwen_batch_provider
from .prefix_kv_audit import CONFIG, checked_reference, differences, summarize_decisions
from training.experiments.paired_visual_ctc import resource_snapshot, evaluate_guard

BETAS=tuple(CONFIG["beta"])
WIDTH=CONFIG["width"]
TOP_K=CONFIG["k"]
MAX_STEPS=CONFIG["steps"]

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--data",type=Path,required=True)
    arg.add_argument("--reference",type=Path,required=True)
    arg.add_argument("--run",type=Path,required=True)
    arg.add_argument("--batch",action="store_true")
    arg.add_argument("--full",action="store_true")
    args=arg.parse_args()
    data,run,reference=args.data,args.run,args.reference
    variant="batch" if args.batch else "single"
    if args.full and (not args.batch or not (run.parent/"batch/verified-smoke-summary.json").is_file()):
        raise RuntimeError("full requires verified batch smoke")
    if args.batch and not (run.parent/"verified-smoke-summary.json").is_file():
        raise RuntimeError("batch requires verified single-beam smoke")
    if run.resolve()==reference.resolve() or reference.resolve() in run.resolve().parents:
        raise ValueError("experiment 30 must not alter experiment 29")
    os.umask(0o077)
    run.mkdir(parents=True,exist_ok=True)
    raw=os.environ.get("LIPLARK_KV30_SWAP_BASELINE")
    baseline=tuple(json.loads(raw)) if raw else None
    if baseline is not None:
        assert tuple(json.loads((run/"swap-baseline.json").read_text())["baseline"])==baseline
    def guard(_=None):
        return evaluate_guard(resource_snapshot(run),baseline)
    guard()
    if os.getpriority(os.PRIO_PROCESS,0)<15 or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")!="0":
        raise RuntimeError("MPS with explicit no-fallback and nice>=15 required")
    root=data/"qwen-asr-vision"
    m=json.loads((reference/"manifest.json").read_text())
    mh=sha(reference/"manifest.json")
    qdir=root/"balanced-scale-8192-20261223"
    bridge_path=qdir/"control_final.pt"
    tok_path=root/"model/tokenizer.json"
    assert sha(bridge_path)==m["provenance"]["bridge_sha"]
    assert sha(tok_path)==m["provenance"]["qwen_tokenizer_sha"]
    # All visual posterior files must have completed the separate cache job.
    assert len(list((reference/"ctc_logprobs").glob("*.pt")))==len(m["rows"])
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
    rows=[r for r in m["rows"] if args.full or r["index"] in m["smoke"]]
    assert len(rows)==(647 if args.full else 15)
    results=run/("full" if args.full else "smoke"); results.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            guard()
            dst=results/f'{r["index"]:04d}.json'
            ref_path=reference/"full"/dst.name
            ref=checked_reference(mh,r,json.loads(ref_path.read_text()))
            if dst.exists():
                prior=json.loads(dst.read_text())
                assert prior["reference_sha"]==sha(ref_path) and prior["manifest_sha"]==mh
                assert prior["config"]==CONFIG and len(prior["comparisons"])==3
                assert prior.get("variant","single")==variant
                for comparison, arm in zip(prior["comparisons"],ref["arms"]):
                    assert not differences(comparison["reference"],arm)
                    assert differences(arm,comparison["cached"])==comparison["output_differences"]
                    assert edit_distance(r["ref"],comparison["cached"]["pred"])==comparison["cached"]["edits"]
                continue
            if args.full and r["index"] in m["smoke"]:
                # The identical same-boot batch smoke already computed and audited
                # these fixed examples. Reuse only after strict historical verification.
                source=run.parent/"batch/smoke"/dst.name
                prior=json.loads(source.read_text())
                assert prior["reference_sha"]==sha(ref_path) and prior["manifest_sha"]==mh
                assert prior["index"]==r["index"] and prior["condition"]==r["condition"]
                assert prior["config"]==CONFIG and prior["variant"]=="batch" and len(prior["comparisons"])==3
                for comparison, arm in zip(prior["comparisons"],ref["arms"]):
                    assert not differences(comparison["reference"],arm)
                    assert not differences(arm,comparison["cached"]) and comparison["output_differences"]==[]
                    assert comparison["audit"]["finite"]
                prior["reused_batch_smoke_sha"]=sha(source)
                tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(prior,ensure_ascii=False));tmp.replace(dst)
                continue
            path=features/f'{r["index"]:04d}.pt'
            assert sha(path)==r["feature_sha"]
            f=torch.load(path,weights_only=True,map_location="cpu")
            assert f["index"]==r["index"] and f["f"].shape==(1,f["frames"],768)
            c=torch.load(reference/"ctc_logprobs"/f'{r["index"]:04d}.pt',weights_only=True,map_location="cpu")
            assert c["index"]==r["index"] and c["manifest_sha"]==mh and c["feature_sha"]==r["feature_sha"]
            assert c["log_probs"].shape==(f["frames"],len(m["chars"]))
            scorer=IncrementalPrefixScorer(c["log_probs"].tolist())
            z=q.proj(bridge(f["f"].float().to(device)))
            greedy,trunc=q.decode(z)
            assert normalize(greedy)==ref["native_greedy"] and trunc==ref["native_truncated"]
            context=torch.cat((q.pre,z,q.suf),dim=1)
            calls=0
            peak={}
            def sample_memory():
                # These are observed MPS tensor/driver allocation samples, not
                # an allocator-internal true peak. Compare separate passes.
                for key,value in (("tensor_bytes",torch.mps.current_allocated_memory()),
                                  ("driver_bytes",torch.mps.driver_allocated_memory())):
                    peak[key]=max(peak.get(key,0),int(value))
            def reference_logits(ids):
                nonlocal calls
                calls+=1
                if calls%8==0: guard()
                x=torch.cat((context,q.embed(list(ids))),dim=1) if ids else context
                result=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                sample_memory()
                return result
            def topk(logits,k):
                values,indices=logits.log_softmax(-1).topk(k)
                return list(zip(indices.tolist(),values.tolist()))
            def timed(provider,beta,batch=False):
                torch.mps.synchronize()
                torch.mps.empty_cache()
                peak.clear()
                sample_memory()
                t=time.monotonic()
                b,stats=search(None if batch else provider,mapper,scorer,char_ids,q.stop_ids,beta=beta,
                               beam_width=WIDTH,candidate_k=TOP_K,max_steps=MAX_STEPS,
                               batch_topk=provider if batch else None)
                torch.mps.synchronize()
                seconds=time.monotonic()-t
                pred=q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else ""
                if b and not b.pending:
                    assert normalize(pred)==normalize(b.text)
                pred=normalize(pred)
                return dict(beta=beta,pred=pred,tokens=list(b.tokens) if b else [],
                            finished=bool(b and b.finished),exhausted=b is None,
                            incomplete_utf8=bool(b and b.pending),stats=stats,
                            seconds=seconds,edits=edit_distance(r["ref"],pred),sampled_mps_peak=dict(peak))
            cached_provider=qwen_batch_provider if args.batch else qwen_provider
            comparisons=[]
            for beta,arm in zip(BETAS,ref["arms"]):
                guard()
                # Full mode compares each independent prediction against the
                # immutable historical result; no repeated full-prefix decoding
                # or audit of every row.15 predeclared smoke rows retain audits.
                if args.full:
                    cached=timed(cached_provider(q,context,guard,sample_memory=sample_memory),beta,batch=True)
                    comparisons.append(dict(beta=beta,reference=arm,cached=cached,audit=None,
                                            output_differences=differences(arm,cached)))
                    torch.mps.empty_cache()
                    continue
                before=timed(lambda ids,k: topk(reference_logits(ids),k),beta)
                # Fail closed if the historical reference itself does not replay.
                if differences(arm,before):
                    raise RuntimeError(f"historical reference drift: {r['index']} {beta} {differences(arm,before)}")
                cached=timed(cached_provider(q,context,guard,sample_memory=sample_memory),beta,batch=args.batch)
                metric=dict(calls=0,finite=True,max_abs_logit_error=0.0,max_abs_logp_error=0.0,
                            order_mismatch=0,set_mismatch=0,first_mismatch_depth=None,
                            max_common_logp_error=0.0)
                def audit(ids,logits,opts):
                    exact=reference_logits(ids)
                    if not (torch.isfinite(exact).all() and torch.isfinite(logits).all()):
                        metric["finite"]=False
                        raise RuntimeError("non-finite Qwen logits")
                    metric["calls"]+=1
                    metric["max_abs_logit_error"]=max(metric["max_abs_logit_error"],
                                                   float((exact-logits).abs().max()))
                    metric["max_abs_logp_error"]=max(metric["max_abs_logp_error"],
                       float((exact.log_softmax(-1)-logits.log_softmax(-1)).abs().max()))
                    d=summarize_decisions(topk(exact,TOP_K),opts)
                    metric["order_mismatch"]+=not d["order_equal"]
                    metric["set_mismatch"]+=not d["set_equal"]
                    if not d["order_equal"] and metric["first_mismatch_depth"] is None:
                        metric["first_mismatch_depth"]=len(ids)
                    if d["max_common_logp_error"] is not None:
                        metric["max_common_logp_error"]=max(metric["max_common_logp_error"],d["max_common_logp_error"])
                # Separate audit pass: never count reference recomputation in KV speed.
                audited=timed(cached_provider(q,context,guard,audit=audit,sample_memory=sample_memory),beta,batch=args.batch)
                audit_diff=differences(cached,audited)
                if audit_diff:
                    raise RuntimeError(f"cached repeat drift: {r['index']} {beta} {audit_diff}")
                comparisons.append(dict(beta=beta,reference=before,cached=cached,audit=metric,
                                  output_differences=differences(before,cached)))
                torch.mps.empty_cache()
            record=dict(variant=variant,index=r["index"],condition=r["condition"],manifest_sha=mh,
                        reference_sha=sha(ref_path),config=CONFIG,comparisons=comparisons,
                        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(record,ensure_ascii=False));tmp.replace(dst)
            print("KV full" if args.full else "KV smoke",r["index"],[(v["beta"],v["output_differences"],
                  round(v["reference"]["seconds"],3),round(v["cached"]["seconds"],3))
                  for v in comparisons],flush=True)
            guard()
            torch.mps.empty_cache()
    print("KV FULL DONE" if args.full else "KV SMOKE DONE",len(list(results.glob("*.json"))),flush=True)

if __name__=="__main__": main()
