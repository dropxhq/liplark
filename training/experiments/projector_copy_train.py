"""Experiment32: matched independent visual projector train/freeze ablation."""
from training.storage import save_checkpoint
import argparse,copy,csv,hashlib,json,os,pathlib,random,sys,time
from training.evaluation.cer import normalize,edit_distance
from training.experiments.speaker_invariant_ctc import MANIFEST,sha
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
from training.experiments.projector_copy_teacher import CACHE,MODEL

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("data","source","run"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    p.add_argument("--arm",choices=["A","B"],required=True);p.add_argument("--phase",choices=["smoke","train","greedy"],required=True);a=p.parse_args()
    os.umask(0o077);run=a.run;assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    def guard():return evaluate_guard(resource_snapshot(run),None)
    assert guard()["free_pct"]>=35
    mfile=run/"cache-manifest.json";assert sha(mfile)==CACHE
    m=json.loads(mfile.read_text());assert m["source_manifest"]==MANIFEST
    assert json.loads((run/"cache-verified.json").read_text())["count"]==2472
    tv=json.loads((run/"teacher-verified.json").read_text());assert tv["count"]==2048 and tv["config"]["teacher_sha"]==MODEL
    rows=m["rows"];assert len(rows)==2472 and all(r["split"]=="fit" for r in rows[:2080]) and all(r["split"]=="dev" for r in rows[2080:])
    src=a.source/"manifest.json";assert sha(src)==MANIFEST
    source=json.loads(src.read_text());assert sha(a.data/"meta_train.csv")==source["metadata_sha"]["meta_train.csv"]
    wanted={r["id"]:r for r in (rows[:2080] if a.phase!="greedy" else rows[2080:])}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:
        texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for i,t in texts.items():assert hashlib.sha256(t.encode()).hexdigest()==wanted[i]["text_sha"]
    root=a.data/"qwen-asr-vision";assert sha(root/"model/model.safetensors")==MODEL
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available()
    sys.path.insert(0,str(root/"late-vision-kd-20261223"));import qwen_head as q
    device=torch.device("mps");assert all(not p.requires_grad for p in q.model.parameters())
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
    torch.manual_seed(4119);bridge=Bridge().to(device)
    original_sha=weight_sha(q.proj);vis=copy.deepcopy(q.proj).to(device).train().requires_grad_(a.arm=="B")
    assert weight_sha(vis)==original_sha and not {id(p) for p in vis.parameters()}&{id(p) for p in q.model.parameters()}
    assert sum(p.numel() for p in vis.parameters())==1722240
    with torch.no_grad():
        sample=torch.linspace(-1,1,896,device=device)[None,None]
        assert torch.equal(vis(sample),q.proj(sample))
    config=dict(arm=a.arm,cache=CACHE,teacher=MODEL,teacher_config=tv["config"],bridge_initial=weight_sha(bridge),projector_initial=original_sha,steps=2080,adapter_lr=2e-5,projector_lr=2e-6 if a.arm=="B" else 0,seed=4119,order_seed=7372,kd=.3,static_ce=.5,eos_weight=2,weight_decay=.01,clip=1.)
    def read(path):return torch.load(path,map_location="cpu",weights_only=True)
    def save(v,path):
        save_checkpoint(v,path)
    def state(module):return {k:p.detach().cpu() for k,p in module.state_dict().items()}
    final=run/f"{a.arm}-bridge-final.pt";latest=run/f"{a.arm}-bridge-latest.pt"
    def checkpoint(n):return dict(config=config,n=n,bridge=state(bridge),visual_projector=state(vis),original_projector_sha=weight_sha(q.proj))
    def restore(d):
        assert d["config"]==config and d["original_projector_sha"]==original_sha
        bridge.load_state_dict(d["bridge"],strict=True);vis.load_state_dict(d["visual_projector"],strict=True)
    def feature(i):
        r=rows[i];v=read(run/"features"/f"{i:04d}.pt");assert v["row"]==r and v["cache_manifest_sha"]==CACHE
        return v["f"].to(device)
    def loss(i):
        r=rows[i];text="" if r["condition"]=="still" else texts[r["id"]]
        ids=q.tok.encode(text,add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=device)
        x=torch.cat((q.pre,vis(bridge(feature(i))),q.suf,q.embed(ids[:-1])),dim=1)
        l=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
        assert l.shape[0]==len(ids)
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        def avg(v):return (v*w).sum()/w.sum()
        ce=avg(F.cross_entropy(l,y,reduction="none"))
        if r["condition"]=="still":return .5*ce
        d=read(run/"teacher"/f"{i:04d}.pt");assert d["row"]==r and d["config"]==tv["config"] and torch.equal(y.cpu(),d["ids"])
        top=F.log_softmax(l/2,dim=-1).gather(-1,d["top"].to(device));tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log();prob=d["p"].to(device)
        return ce+.3*4*avg((prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1))
    if a.phase=="greedy":
        d=read(final);restore(d);assert d["n"]==2080;del d
        bridge.eval().requires_grad_(False);vis.eval().requires_grad_(False)
        folder=run/f"{a.arm}-greedy";folder.mkdir(exist_ok=True)
        with torch.inference_mode():
            for i in range(2080,2472):
                r=rows[i];path=folder/f"{i:04d}.json"
                if path.exists():
                    x=json.loads(path.read_text());assert x["row"]==r and x["config"]==config;continue
                guard();t=time.monotonic();pred,trunc=q.decode(vis(bridge(feature(i))));torch.mps.synchronize();sec=time.monotonic()-t
                ref="" if r["condition"]=="still" else texts[r["id"]];pred=normalize(pred)
                result=dict(row=r,config=config,ref=ref,pred=pred,edits=edit_distance(ref,pred),chars=len(ref),truncated=trunc,seconds=sec)
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(path)
                if (i-2080)%16==0:print("GREEDY",a.arm,i-2079,392,guard(),flush=True);torch.mps.empty_cache()
        assert weight_sha(q.proj)==original_sha;print("GREEDY COMPLETE",a.arm,flush=True);return
    groups=[dict(params=list(bridge.parameters()),lr=2e-5)]
    if a.arm=="B":groups.append(dict(params=list(vis.parameters()),lr=2e-6))
    params=[v for g in groups for v in g["params"]]
    assert all(v.requires_grad for v in params) and not {id(p) for p in params}&{id(p) for p in q.model.parameters()}
    opt=torch.optim.AdamW(groups,weight_decay=.01,foreach=False)
    order=list(range(2080));random.Random(7372).shuffle(order);start=0
    if a.phase=="smoke":order=[0,2048]
    elif final.exists():
        d=read(final);assert d["n"]==2080;restore(d);print("ALREADY TRAINED",a.arm);return
    elif latest.exists():
        d=read(latest);restore(d);opt.load_state_dict(d["opt"]);start=d["n"];del d
    for n in range(start,len(order)):
        guard();i=order[n];torch.manual_seed(91920+n);opt.zero_grad(set_to_none=True)
        before=[weight_sha(bridge),weight_sha(vis)] if a.phase=="smoke" else None
        l=loss(i);assert torch.isfinite(l);l.backward()
        assert all(p.grad is None for p in q.model.parameters())
        assert all(p.grad is None for p in vis.parameters()) if a.arm=="A" else any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in vis.parameters())
        g=nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(g) and float(g)>0;opt.step()
        if before:
            assert weight_sha(bridge)!=before[0] and (weight_sha(vis)!=before[1])==(a.arm=="B") and weight_sha(q.proj)==original_sha
        if (n+1)%16==0 or before:print("TRAIN",a.arm,n+1,len(order),float(l.detach()),float(g),guard(),flush=True);torch.mps.empty_cache()
        if a.phase=="train" and ((n+1)%32==0 or n+1==len(order)):
            assert weight_sha(q.proj)==original_sha
            save(dict(**checkpoint(n+1),opt=opt.state_dict()),latest)
    assert weight_sha(q.proj)==original_sha and (weight_sha(vis)!=original_sha)==(a.arm=="B")
    if a.phase=="train":save(checkpoint(len(order)),final)
    print("SMOKE PASS" if a.phase=="smoke" else "TRAIN COMPLETE",a.arm,len(order),guard(),config,flush=True)
if __name__=="__main__":main()
