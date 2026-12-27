"""Evaluate matched gradient accumulation checkpoints on immutable internal dev."""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import subprocess
import time

from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize, edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens, search, repeated_character_excess
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.experiments.recrop_scale_ctc import write
from training.experiments.projector_copy_teacher import MODEL
from training.evaluation.cuda_native_runtime import load_qwen, CudaGuard


def load(p):
    return json.loads(p.read_text())


def rows_for(inner, cfg=None):
    mf=inner/"internal-dev-manifest.json"
    fm=inner/"internal-feature-manifest.json"
    ver=load(inner/"internal-cache-verified.json")
    assert ver["state"]=="verified" and ver["feature_manifest_sha"]==sha(fm) and ver["manifest_sha"]==sha(mf)
    rows=load(mf)["rows"]
    fr={x["index"]:x for x in load(fm)["rows"]}
    bys=collections.defaultdict(list)
    for x in rows:
        if x["condition"]=="real":bys[x["speaker"]].append(x)
    assert len(rows)==len(fr)==332 and len(bys)==15 and sum(map(len,bys.values()))==300
    neg=[dict(x,condition="feature_shuffled") for s,v in sorted(bys.items()) for x in sorted(v,key=lambda x:hashlib.sha256(("620127:"+x["id"]).encode()).hexdigest())[:2]]
    if cfg is not None:
        assert cfg["manifest_sha"]==sha(mf) and cfg["feature_sha"]==sha(fm) and cfg["negative_indices"]==[x["index"] for x in neg]
    return rows+neg,fr,mf,fm,neg


def checkpoint_metadata(r, arm, precision):
    import torch
    paths=[r/f"{arm}-accum{k}-{precision}-final.pt" for k in (1,2,4)]
    results=[load(r/f"{arm}-accum{k}-{precision}-train-result.json") for k in (1,2,4)]
    expected=None
    for k,p,result in zip((1,2,4),paths,results):
        ck=torch.load(p,map_location="cpu",weights_only=True)
        conf=ck["config"]
        assert result["state"]=="passed" and conf==result["config"] and result["processed_samples"]==ck["n"]==6336
        assert result["optimizer_updates"]==conf["optimizer_steps"]==6336//k
        assert conf["phase"]=="train" and conf["precision"]==precision and conf["arm"]==arm and conf["grad_accum_steps"]==k and conf["effective_batch_size"]==k and conf["micro_batch_size"]==1
        assert conf["beta"]==.3 and conf["width"]==4 and conf["k"]==16 and conf["max_decode"]==96
        h=hashlib.sha256()
        for key,v in ck["bridge"].items():
            h.update(key.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        assert h.hexdigest()==ck["bridge_weight_sha"]==result["final_sha"] and result["initial_sha"]!=result["final_sha"]
        common={key:val for key,val in conf.items() if key not in ("grad_accum_steps","effective_batch_size","optimizer_steps")}
        if expected is None:expected=common
        else:assert common==expected
        del ck
    assert len({x["initial_sha"] for x in results})==1
    return paths,results,expected


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    p.add_argument("--arm",choices=["conventional","A","B"],required=True)
    p.add_argument("--precision",choices=["fp32","qwen-fp16"],default="fp32")
    a=p.parse_args()
    d,r=a.data,a.run
    os.umask(0o077)
    assert os.getpriority(os.PRIO_PROCESS,0)>=15
    assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
    guard=CudaGuard(r)
    guard(True)
    import torch
    from torch.nn import functional as F
    from training.experiments.cif_query import Count,CIFQueryBridge
    from training.experiments.conventional_visual_bridge import ConventionalVisualBridge
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    root=d/"qwen-asr-vision"
    inner=r.parent/"repetition-grounding-20261227"
    files,train_results,common=checkpoint_metadata(r,a.arm,a.precision)
    m=load(root/"ctc-prefix-fusion-20261224/manifest.json")
    tokpath=root/"model/tokenizer.json"
    vcp=root/"visual-deep-scale-20261226/B-train-final.pt"
    assert sha(vcp)==common["visual_sha"]=="260fed3df1b658a98b826f34c66d402c194eaad854a7c55e3b41d0de01229bd3"
    assert sha(root/"model/model.safetensors")==common["model_sha"]==MODEL and sha(tokpath)==m["provenance"]["qwen_tokenizer_sha"]
    rows,fr,mf,fm,neg=rows_for(inner)
    ns=torch.load(vcp,map_location="cpu",weights_only=True,mmap=True)
    assert ns["n"]==41472
    weight=ns["head"]["weight"].clone().float()
    bias=ns["head"]["bias"].clone().float()
    del ns
    models=[]
    for path in files:
        if a.arm=="conventional":
            model=ConventionalVisualBridge()
        else:
            cp=r.parent/"cif-query-20261227/count.pt"
            assert sha(cp)==common["count_sha"]
            count=Count()
            count.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["count"],strict=True)
            model=CIFQueryBridge(a.arm,count,weight,bias)
        ck=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(ck["bridge"],strict=True)
        models.append(model.to(device).eval().requires_grad_(False))
        del ck
    q=load_qwen(root/"model")
    mapper=ByteLevelTokens(load(tokpath))
    charids={c:i for i,c in enumerate(m["chars"])}
    cfg=dict(phase="internal",arm=a.arm,train_precision=a.precision,eval_precision="fp32",device=torch.cuda.get_device_name(0),torch=str(torch.__version__),checkpoints=[sha(p) for p in files],initial_sha=train_results[0]["initial_sha"],visual_sha=sha(vcp),model_sha=MODEL,manifest_sha=sha(mf),feature_sha=sha(fm),beta=.3,width=4,k=16,max_decode=96,penalty=0,negative_indices=[x["index"] for x in neg],seed=620127)
    out=r/"internal"
    out.mkdir(exist_ok=True)
    def decode(model,f,lp,row):
        torch.cuda.synchronize()
        ts=time.monotonic()
        z=q.proj(model(f))
        context=torch.cat((q.pre,z,q.suf),dim=1)
        scorer=IncrementalPrefixScorer(lp.tolist())
        bb,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,guard))
        torch.cuda.synchronize()
        pred=normalize(q.tok.decode(list(bb.tokens),skip_special_tokens=True) if bb else "")
        if bb and not bb.pending:assert pred==normalize(bb.text)
        return dict(pred=pred,tokens=list(bb.tokens) if bb else [],finished=bool(bb and bb.finished),edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-ts,repeat_excess=repeated_character_excess(pred),visual_tokens=z.shape[1],memory=model.metrics,stats=stats)
    with torch.inference_mode():
        for row in rows:
            guard()
            i=row["index"]
            rec=fr[i]
            fp=inner/"internal-features"/f"{i:04d}.pt"
            dst=out/f'{row["condition"]}-{i:04d}.json'
            assert sha(fp)==rec["feature_sha"]
            if dst.exists():
                x=load(dst)
                assert x["config"]==cfg and x["feature_sha"]==rec["feature_sha"] and x["id"]==row["id"]
                continue
            f=torch.load(fp,map_location="cpu",weights_only=True)["f"].float()
            if row["condition"]=="feature_shuffled":
                f=f[:,torch.randperm(f.shape[1],generator=torch.Generator().manual_seed(620127+i))]
            lp=F.linear(f,weight,bias)[0].double().log_softmax(-1).float()
            arms=[decode(model,f.to(device),lp,row) for model in models]
            assert len({x["visual_tokens"] for x in arms})==1
            write(dst,dict(config=cfg,index=i,id=row["id"],condition=row["condition"],ref_sha=hashlib.sha256(row["ref"].encode()).hexdigest(),feature_sha=rec["feature_sha"],arms=arms))
            print("CUDA ACCUM",len(list(out.glob("*.json"))),len(rows),row["condition"],i,[x["edits"] for x in arms],[x["finished"] for x in arms],guard.metrics,flush=True)
            torch.cuda.empty_cache()
    assert len(list(out.glob("*.json")))==len(rows)==362
    write(r/"internal-complete.json",dict(state="complete",count=len(rows),config=cfg,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    main()
