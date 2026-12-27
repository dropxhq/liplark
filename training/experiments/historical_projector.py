"""Exp34: change only the copied visual projector of the 57.6584% checkpoint."""
from training.storage import save_checkpoint
import argparse,copy,csv,hashlib,json,os,pathlib,random,sys,time,math
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import checked_reference,differences
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
from training.experiments.projector_copy_teacher import MODEL
REFSHA="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
BRIDGE="1b51cd3b84951feb019102c6605af246831240e7e0fb63100e8df1936715c755"

def prepare(data,run):
    root=data/"qwen-asr-vision";qdir=root/"balanced-scale-8192-20261223";prior=root/"balanced-scale-2048-20261223";warm=root/"warm2a-logit-kd-20261223";ref=root/"ctc-prefix-fusion-20261224"
    assert sha(ref/"manifest.json")==REFSHA and sha(qdir/"control_final.pt")==BRIDGE
    m=json.loads((ref/"manifest.json").read_text());assert len(m["rows"])==647 and m["provenance"]["bridge_sha"]==BRIDGE
    init=json.loads((qdir/"initial_manifest.json").read_text())
    rows=[x for x in init if x["split"]=="train"]+[json.loads(l) for l in (prior/"new_train.jsonl").read_text().splitlines()]
    assert len(rows)==2080 and len({r["index"] for r in rows})==2080 and len({r["id"] for r in rows})==2080
    assert sum(r["condition"]=="real" for r in rows)==2048 and sum(r["condition"]=="still" for r in rows)==32
    assert not {r["id"].split("_")[0] for r in rows}&{r["id"].split("_")[0] for r in m["rows"] if r["condition"]!="still"}
    wanted={r["id"]:r for r in rows if r["condition"]=="real"}
    with (data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f: texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for k,t in texts.items():assert t==normalize(wanted[k]["ref"])
    spec=[]
    for r in rows:
        assert r["split"]=="train";i=r["index"];old=i<1191
        feature=(warm/"enhanced_features" if old else prior/"features")/f"{i:04d}.pt"
        teacher=(warm/"teacher" if old else prior/"teacher")/f"{i:04d}.pt" if r["condition"]=="real" else None
        assert feature.is_file() and (teacher is None or teacher.is_file())
        spec.append(dict(row=r,feature=str(feature.relative_to(root)),feature_sha=sha(feature),teacher=str(teacher.relative_to(root)) if teacher else None,teacher_sha=sha(teacher) if teacher else None))
    obj=dict(reference_manifest=REFSHA,source_bridge=BRIDGE,metadata_sha=sha(data/"meta_train.csv"),rows=spec,epochs=1,static_repeats=4,steps=2176,order_seed=20261225,ce=1.,kd=.3,temperature=2.,topk=64,eos_weight=2.,static_ce=.5,lr=2e-6,weight_decay=.01,grad_clip=1.,teacher_provenance="historical control training caches; exact file SHA pinned; actual token and probability checks during train; no original per-file audio model SHA")
    target=run/"train-manifest.json";encoded=json.dumps(obj,sort_keys=True,ensure_ascii=False)
    if target.exists():assert target.read_text()==encoded
    else:target.write_text(encoded)
    return obj
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True)
    p.add_argument("--phase",choices=("prepare","baseline","smoke","train","eval"),required=True);a=p.parse_args()
    os.umask(0o077);a.run.mkdir(exist_ok=True);root=a.data/"qwen-asr-vision";qdir=root/"balanced-scale-8192-20261223";ref=root/"ctc-prefix-fusion-20261224"
    assert os.getpriority(os.PRIO_PROCESS,0)>=15
    def guard():return evaluate_guard(resource_snapshot(a.run),None)
    assert guard()["free_pct"]>=35
    if a.phase=="prepare":
        o=prepare(a.data,a.run);print("PREPARED",len(o["rows"]),sha(a.run/"train-manifest.json"),flush=True);return
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    manifest=a.run/"train-manifest.json";spec=json.loads(manifest.read_text());ms=sha(manifest)
    assert spec["reference_manifest"]==REFSHA and spec["source_bridge"]==BRIDGE and len(spec["rows"])==2080
    assert sha(a.data/"meta_train.csv")==spec["metadata_sha"] and sha(ref/"manifest.json")==REFSHA
    assert sha(qdir/"control_final.pt")==BRIDGE and sha(root/"model/model.safetensors")==MODEL
    m=json.loads((ref/"manifest.json").read_text());tok_path=root/"model/tokenizer.json";assert sha(tok_path)==m["provenance"]["qwen_tokenizer_sha"]
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available()
    sys.path.insert(0,str(qdir));import qwen_head as q
    dev=torch.device("mps");assert all(not v.requires_grad for v in q.model.parameters())
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,x):
            n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
    def weight_sha(module):
        h=hashlib.sha256()
        for k,t in module.state_dict().items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    bridge=Bridge();d=torch.load(qdir/"control_final.pt",map_location="cpu",weights_only=True);assert d["n"]==8704 and d["name"]=="control";bridge.load_state_dict(d["bridge"],strict=True);del d;bridge.eval().requires_grad_(False).to(dev)
    orig=weight_sha(q.proj);bs=weight_sha(bridge);vis=copy.deepcopy(q.proj).to(dev).eval()
    assert orig=="81de02be787197dfcd50cf06cad173a9c8ab91d654b4b0b302a723f4ff9ecaba" and weight_sha(vis)==orig
    assert not {id(t) for t in vis.parameters()}&{id(t) for t in q.model.parameters()}
    assert sum(t.numel() for t in vis.parameters())==1722240
    with torch.no_grad():
        probe=torch.linspace(-1,1,896,device=dev)[None,None];assert torch.equal(vis(probe),q.proj(probe))
    config=dict(train_manifest=ms,reference_manifest=REFSHA,source_bridge=BRIDGE,bridge_weight_sha=bs,original_projector_sha=orig,model=MODEL,lr=2e-6,steps=2176,seed=20261225,kd=.3,temperature=2.,static_ce=.5,eos_weight=2.,clip=1.,weight_decay=.01)
    def unchanged():assert weight_sha(bridge)==bs and weight_sha(q.proj)==orig
    def save(obj,path):
        save_checkpoint(obj,path)
    latest=a.run/"B-latest.pt";final=a.run/"B-final.pt"
    def checkpoint(n):return dict(n=n,config=config,visual_projector={k:v.detach().cpu() for k,v in vis.state_dict().items()},projector_sha=weight_sha(vis))
    def restore(d):
        assert d["config"]==config;vis.load_state_dict(d["visual_projector"],strict=True);assert d["projector_sha"]==weight_sha(vis)
    if a.phase in ("baseline","eval"):
        if a.phase=="eval":
            d=torch.load(final,map_location="cpu",weights_only=True);restore(d);assert d["n"]==2176 and weight_sha(vis)!=orig;del d
        vis.eval().requires_grad_(False)
        folder=a.run/("A-smoke" if a.phase=="baseline" else "B-eval");folder.mkdir(exist_ok=True)
        mapper=ByteLevelTokens(json.loads(tok_path.read_text()));char_ids={c:i for i,c in enumerate(m["chars"])}
        rows=[r for r in m["rows"] if a.phase=="eval" or r["index"] in m["smoke"]]
        csha=None if a.phase=="baseline" else sha(final)
        with torch.inference_mode():
            for count,r in enumerate(rows,1):
                guard();i=r["index"];dst=folder/f"{i:04d}.json";ref_path=ref/"full"/dst.name;old=checked_reference(REFSHA,r,json.loads(ref_path.read_text()))
                if dst.exists():
                    v=json.loads(dst.read_text());assert v["row"]==r and v["config"]==config and v["checkpoint_sha"]==csha and v["reference_sha"]==sha(ref_path) and v["fusion"]["edits"]==edit_distance(r["ref"],v["fusion"]["pred"])
                    if a.phase=="baseline":assert not differences(old["arms"][2],v["fusion"])
                    continue
                path=root/"warm2a-logit-kd-20261223/enhanced_features"/dst.with_suffix(".pt").name;assert sha(path)==r["feature_sha"]
                f=torch.load(path,map_location="cpu",weights_only=True);assert f["index"]==i and f["f"].shape==(1,f["frames"],768)
                c=torch.load(ref/"ctc_logprobs"/dst.with_suffix(".pt").name,map_location="cpu",weights_only=True);assert c["index"]==i and c["manifest_sha"]==REFSHA and c["feature_sha"]==r["feature_sha"]
                assert c["log_probs"].shape==(f["frames"],len(m["chars"]))
                z=vis(bridge(f["f"].float().to(dev)));pred,trunc=q.decode(z);pred=normalize(pred);context=torch.cat((q.pre,z,q.suf),dim=1)
                scorer=IncrementalPrefixScorer(c["log_probs"].tolist());torch.mps.synchronize();t=time.monotonic()
                provider=qwen_batch_provider(q,context,guard);b,stats=search(None,mapper,scorer,char_ids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=provider)
                torch.mps.synchronize();sec=time.monotonic()-t
                text=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True)) if b else ""
                if b and not b.pending:assert text==normalize(b.text)
                v=dict(beta=.3,pred=text,tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,seconds=sec,edits=edit_distance(r["ref"],text))
                if a.phase=="baseline":
                    assert pred==old["native_greedy"] and trunc==old["native_truncated"]
                    assert not differences(old["arms"][2],v),differences(old["arms"][2],v)
                item=dict(row=r,config=config,checkpoint_sha=csha,reference_sha=sha(ref_path),greedy=pred,greedy_edits=edit_distance(r["ref"],pred),greedy_truncated=trunc,fusion=v)
                tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(item,ensure_ascii=False));tmp.replace(dst)
                if count%16==0 or count==1:print(a.phase,count,len(rows),guard(),flush=True);torch.mps.empty_cache()
        unchanged();print("COMPLETE",a.phase,len(rows),flush=True);return
    assert len(list((a.run/"A-smoke").glob("*.json")))==15
    vis.train().requires_grad_(True);parameters=list(vis.parameters());assert all(v.requires_grad for v in parameters)
    opt=torch.optim.AdamW(parameters,lr=2e-6,weight_decay=.01,foreach=False)
    real=[x for x in spec["rows"] if x["row"]["condition"]=="real"];still=[x for x in spec["rows"] if x["row"]["condition"]=="still"];assert len(real)==2048 and len(still)==32
    order=real+still*4;random.Random(20261225).shuffle(order);start=0
    if a.phase=="smoke":order=[real[0],still[0]]
    elif final.exists():
        d=torch.load(final,map_location="cpu",weights_only=True);restore(d);assert d["n"]==len(order);print("ALREADY TRAINED");return
    elif latest.exists():
        d=torch.load(latest,map_location="cpu",weights_only=True);restore(d);opt.load_state_dict(d["opt"]);start=d["n"];del d
    for n in range(start,len(order)):
        guard();item=order[n];r=item["row"];feature=root/item["feature"];assert sha(feature)==item["feature_sha"]
        d=torch.load(feature,map_location="cpu",weights_only=True);assert d["index"]==r["index"] and d["f"].shape==(1,d["frames"],768) and torch.isfinite(d["f"]).all()
        with torch.no_grad():h=bridge(d["f"].float().to(dev))
        ids=q.tok.encode(normalize(r["ref"]),add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=dev)
        z=vis(h);x=torch.cat((q.pre,z,q.suf,q.embed(ids[:-1])),dim=1);l=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits[0].float();assert l.shape[0]==len(ids)
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        def avg(v):return (v*w).sum()/w.sum()
        ce=avg(F.cross_entropy(l,y,reduction="none"));kd=l.new_zeros(())
        if r["condition"]=="real":
            path=root/item["teacher"];assert sha(path)==item["teacher_sha"];d=torch.load(path,map_location="cpu",weights_only=True)
            assert d["index"]==r["index"] and d["id"]==r["id"] and torch.equal(y.cpu(),d["ids"])
            assert d["top"].shape==(len(ids),64) and d["p"].shape==(len(ids),65) and torch.isfinite(d["p"]).all() and (d["p"]>=0).all() and torch.allclose(d["p"].sum(-1),torch.ones(len(ids)),atol=1e-4)
            assert (d["top"]>=0).all() and (d["top"]<l.shape[-1]).all() and (d["top"].sort(-1).values.diff(dim=-1)>0).all()
            top=F.log_softmax(l/2,dim=-1).gather(-1,d["top"].to(dev));tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log();prob=d["p"].to(dev)
            kd=4*avg((prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1));loss=ce+.3*kd
        else:loss=.5*ce
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        assert all(p.grad is None for p in q.model.parameters()) and all(p.grad is None for p in bridge.parameters())
        g=nn.utils.clip_grad_norm_(parameters,1.);assert torch.isfinite(g) and float(g)>0
        old=weight_sha(vis) if a.phase=="smoke" else None;opt.step()
        if old:assert weight_sha(vis)!=old;unchanged()
        if (n+1)%16==0 or n==0 or old:print("TRAIN",n+1,len(order),float(ce),float(kd),float(g),guard(),flush=True);torch.mps.empty_cache()
        if a.phase=="train" and ((n+1)%32==0 or n+1==len(order)):
            unchanged();save(dict(**checkpoint(n+1),opt=opt.state_dict()),latest)
    unchanged();assert weight_sha(vis)!=orig
    if a.phase=="train":save(checkpoint(len(order)),final)
    print("COMPLETE",a.phase,len(order),guard(),flush=True)
if __name__=="__main__":main()
