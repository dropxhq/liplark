"""Exp44: paired official-vs-runtime recropped fit training; same historical bridge.
Frozen Exp39 recrop features and Qwen decoder; no text/target length input.
"""
import argparse,collections,hashlib,importlib.util,json,os,pathlib,time,csv,random,copy
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");p.add_argument("--arm",choices=["A","B"],required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    a.run.mkdir(exist_ok=True,parents=True);guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";mf=ref/"manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pr=m["provenance"];rows=m["rows"];source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fmh=sha(fm);assert fmh=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
    best=json.loads((source/"qwen-verified-summary.json").read_text());assert best["state"]=="verified" and best["manifest_sha"]==mh and best["recrop_feature_manifest_sha"]==fmh and best["metrics"]["real"]["new"]["edits"]==10575
    fr={r["index"]:r for r in json.loads(fm.read_text())["rows"]};assert len(fr)==647
    qdir=root/"balanced-scale-8192-20261223";bridge_path=qdir/"control_final.pt";tok_path=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth";assert sha(bridge_path)==pr["bridge_sha"] and sha(tok_path)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"]
    from training.experiments.projector_copy_teacher import MODEL
    assert sha(root/"model/model.safetensors")==MODEL
    ns=torch.load(native,map_location="cpu",weights_only=True,mmap=True);weight=ns["ctc.ctc_lo.weight"].clone().float();bias=ns["ctc.ctc_lo.bias"].clone().float();del ns
    spec=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py");q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);assert not any(x.requires_grad for x in q.model.parameters())
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,f):
            t=f.shape[1];n=t*4;n=(n//100)*13+(n%100+7)//8
            y=self.inp(self.norm(f))
            x=F.interpolate(y.transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2)
            x=x+self.conv(x.transpose(1,2)).transpose(1,2);i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
            return self.out(x+self.ff(x))
    bridge=Bridge();ck=torch.load(bridge_path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.eval().requires_grad_(False).to(device)
    assert sum(v.numel() for v in bridge.parameters())==3285888
    mapper=ByteLevelTokens(json.loads(tok_path.read_text()));charids={c:i for i,c in enumerate(m["chars"])}
    smoke=choose(rows)
    rawrun=a.data/"raw-face-20261225/fit-motion-ablation-20261225";trainmf=a.run/"manifest.json"
    assert sha(trainmf)==sha(rawrun/"manifest.json")=="c62ee4ff916187cd516645b8d685564021551bdd2a8c3f1aa09dca978d55e76e"
    ri=rawrun/"feature-index.json";oi=a.run/"official-index.json";assert sha(ri)=="32387c56e8510c7f49c859681f6bb7e9cd256c89276865be3fffe3cb77e768db"
    rawidx=json.loads(ri.read_text());offidx=json.loads(oi.read_text());assert rawidx["manifest_sha"]==offidx["manifest_sha"]==sha(trainmf)
    train=json.loads(trainmf.read_text());assert len(rawidx["records"])==len(offidx["records"])==133
    assert [x["row"] for x in rawidx["records"]]==[x["row"] for x in offidx["records"]]==train["rows"]
    # All 16 speakers belong to the original Exp31 fit partition, including
    # the 4 speakers used as Exp40 component-dev, NOT Exp31 dev/locked.
    split=root/"speaker-invariant-20261225/manifest.json";assert sha(split)=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    allowed=set(json.loads(split.read_text())["split_speakers"]["fit"])
    assert {x["speaker"] for x in train["rows"]}<=allowed and len({x["speaker"] for x in train["rows"]})==16
    assert not {x["speaker"] for x in train["rows"]}&{r["id"].split("_")[0] for r in rows}
    assert sha(a.data/"meta_train.csv")==train["meta_sha"]
    ids={x["id"] for x in train["rows"]}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    assert set(texts)==ids
    def digest(mod):
        h=hashlib.sha256()
        for name,v in mod.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    initial_sha=digest(bridge);proj_sha=digest(q.proj)
    initial={k:v.detach().cpu().clone() for k,v in bridge.state_dict().items()}
    cfg=dict(arm=a.arm,source_manifest_sha=mh,feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],initial_sha=initial_sha,projector_sha=proj_sha,model_sha=MODEL,beta=.3,width=4,k=16,steps=96,train_manifest_sha=sha(trainmf),official_index_sha=sha(oi),raw_index_sha=sha(ri),train_steps=266,seed=442026,lr=2e-5,eos_weight=2.,static_ce=.5,smoke=smoke)
    conf=a.run/f"{a.arm}-config.json";encoded=json.dumps(cfg,sort_keys=True)
    if conf.exists():assert conf.read_text()==encoded
    else:conf.write_text(encoded)
    selected=offidx["records"] if a.arm=="A" else rawidx["records"];folder=a.run/"official-features" if a.arm=="A" else rawrun/"features"
    for rec in selected:assert sha(folder/f"{rec['index']:03d}.pt")==rec["sha"]
    order=[]
    for epoch in range(2):
        group=selected.copy();random.Random(cfg["seed"]+epoch).shuffle(group);order+=group
    assert len(order)==266
    def freeze_audit():
        assert digest(q.proj)==proj_sha and all(p.grad is None for p in q.model.parameters())
    def save(obj,dst):
        tmp=dst.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(dst)
    final=a.run/f"{a.arm}-final.pt";latest=a.run/f"{a.arm}-latest.pt"
    def train_step(rec,opt):
        guard(a.run);row=rec["row"];path=folder/f"{rec['index']:03d}.pt";assert sha(path)==rec["sha"]
        obj=torch.load(path,map_location="cpu",weights_only=True);assert obj["manifest_sha"]==sha(trainmf) and obj["row"]==row and obj["f"].shape==(1,rec["frames"],768)
        f=obj["f"].float().to(device);text=texts[row["id"]] if row["condition"]=="real" else ""
        assert len(text)==row["chars"] and hashlib.sha256(text.encode()).hexdigest()==row["ref_sha"]
        ids=q.tok.encode(text,add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=device)
        context=torch.cat((q.pre,q.proj(bridge(f)),q.suf,q.embed(ids[:-1])),dim=1);l=q.model(inputs_embeds=context,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        ce=(F.cross_entropy(l,y,reduction="none")*w).sum()/w.sum();loss=ce if text else .5*ce
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        g=nn.utils.clip_grad_norm_(bridge.parameters(),1.);assert torch.isfinite(g) and float(g)>0;opt.step()
        return float(ce.detach()),float(g)
    # First replay baseline exactly on a predeclared smoke sample, using
    # original weights. All 49 controls are verified below after training.
    if not final.exists():
        assert not a.full
        bridge.eval().requires_grad_(True);opt=torch.optim.AdamW(bridge.parameters(),lr=cfg["lr"],weight_decay=.01,foreach=False)
        start=0
        if latest.exists():
            ck=torch.load(latest,map_location="cpu",weights_only=True);assert ck["config"]==cfg;bridge.load_state_dict(ck["bridge"],strict=True);assert ck["weight_sha"]==digest(bridge);opt.load_state_dict(ck["opt"]);start=ck["n"];del ck
        else:
            r=next(x for x in selected if x["row"]["condition"]=="real")
            st=next(x for x in selected if x["row"]["condition"]=="still")
            m1=train_step(r,opt);assert digest(bridge)!=initial_sha;freeze_audit();m2=train_step(st,opt);freeze_audit()
            print("GRADIENT_SMOKE",a.arm,m1,m2,flush=True)
            bridge.load_state_dict(initial,strict=True);assert digest(bridge)==initial_sha
            opt=torch.optim.AdamW(bridge.parameters(),lr=cfg["lr"],weight_decay=.01,foreach=False)
        for j in range(start,len(order)):
            v=train_step(order[j],opt)
            if (j+1)%16==0 or j==0:print("TRAIN",a.arm,j+1,len(order),v,guard(a.run),flush=True);torch.mps.empty_cache()
            if (j+1)%32==0 or j+1==len(order):
                freeze_audit();save(dict(config=cfg,n=j+1,bridge={k:v.detach().cpu() for k,v in bridge.state_dict().items()},weight_sha=digest(bridge),opt=opt.state_dict()),latest)
        save(dict(config=cfg,n=len(order),bridge={k:v.detach().cpu() for k,v in bridge.state_dict().items()},weight_sha=digest(bridge)),final);del opt
        print("TRAIN_COMPLETE",a.arm,sha(final),flush=True)
    d=torch.load(final,map_location="cpu",weights_only=True);assert d["config"]==cfg and d["n"]==266;trained=d["bridge"];assert d["weight_sha"]!=initial_sha;bridge.load_state_dict(trained,strict=True);assert digest(bridge)==d["weight_sha"];del d
    bridge.eval().requires_grad_(False);freeze_audit();torch.mps.empty_cache();csha=sha(final)
    # Historical control is evaluated on arm A only; arm B uses same fixed baseline.
    if a.full:
        verified=json.loads((a.run/"pilot-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["full_gate"]
    out=a.run/f"{a.arm}-results";out.mkdir(exist_ok=True)
    def decode(f,lp,row):
        z=q.proj(bridge(f));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();t=time.monotonic()
        b,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(a.run)))
        torch.mps.synchronize();pred=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else "")
        if b and not b.pending:assert pred==normalize(b.text)
        return dict(beta=.3,pred=pred,tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-t)
    with torch.inference_mode():
        for r in rows:
            if not a.full and r["index"] not in smoke:continue
            guard(a.run);k=r["index"];rec=fr[k];stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");baseline=json.loads(rp.read_text());assert baseline["feature_sha"]==rec["feature_sha"] and baseline["n"]==len(r["ref"]) and baseline["ref_sha"]==hashlib.sha256(r["ref"].encode()).hexdigest()
            dst=out/(stem+".json")
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==cfg and o["checkpoint_sha"]==csha and o["baseline_sha"]==sha(rp) and o["feature_sha"]==rec["feature_sha"];continue
            fp=source/"recrop-features"/(stem+".pt");assert sha(fp)==rec["feature_sha"];f=torch.load(fp,map_location="cpu",weights_only=True)["f"]
            lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float();assert torch.isfinite(lp).all()
            x=f.float().to(device)
            # All pilot original predictions must exactly reproduce Exp39; full
            # stage reuses historical baseline after the fixed smoke is proven.
            control=None
            if k in smoke and a.arm=="A":
                bridge.load_state_dict(initial,strict=True);control=decode(x,lp,r);assert not differences(control,baseline["output"]),(k,differences(control,baseline["output"]));bridge.load_state_dict(trained,strict=True)
            adaptive=decode(x,lp,r)
            res=dict(checkpoint_sha=csha,index=k,id=r["id"],condition=r["condition"],tag=r["tag"],ref_n=len(r["ref"]),baseline_sha=sha(rp),feature_sha=rec["feature_sha"],config=cfg,control=control,adaptive=adaptive)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(res,ensure_ascii=False));tmp.replace(dst)
            print("DOMAIN",a.arm,len(list(out.glob("*.json"))),k,baseline["output"]["edits"],adaptive["edits"],adaptive["finished"],flush=True);torch.mps.empty_cache()
    assert len(list(out.glob("*.json")))==(647 if a.full else 49);print("COMPLETE",flush=True)
if __name__=="__main__":main()
