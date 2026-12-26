"""Exp46: variable-length CIF-style visual bridge, train fit-only cached features."""
import argparse,collections,hashlib,importlib.util,json,os,pathlib,time,random,copy
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.learned_time_density import TimeDensity
from training.evaluation.variable_cif import base_count,integrate,quantity,count
from training.evaluation.ctc_guided_temporal_warp import choose

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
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
        def forward(self,f,density=None):
            t=f.shape[1];n=base_count(t);n=n if density is None else count(density,n)
            y=self.inp(self.norm(f))
            x=F.interpolate(y.transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2) if density is None else integrate(y,density,n)
            x=x+self.conv(x.transpose(1,2)).transpose(1,2);i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
            return self.out(x+self.ff(x))
    bridge=Bridge();ck=torch.load(bridge_path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.eval().requires_grad_(False).to(device)
    assert sum(v.numel() for v in bridge.parameters())==3285888
    mapper=ByteLevelTokens(json.loads(tok_path.read_text()));charids={c:i for i,c in enumerate(m["chars"])}
    smoke=choose(rows)
    train_manifest=a.run/"train-manifest.json";spec=json.loads(train_manifest.read_text());ms=sha(train_manifest)
    assert ms=="3d4a2890c229b296b059bbd5bbcb1e2027d4ce0319bad6d3cdd75944ae02b4c6"
    assert len(spec["rows"])==528 and spec["steps"]==1088
    torch.manual_seed(spec["seed"])
    head=TimeDensity().to(device);initial=copy.deepcopy(head.state_dict())
    cfg=dict(source_manifest_sha=mh,feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],model_sha=MODEL,beta=.3,width=4,k=16,steps=96,train_manifest_sha=ms,train_steps=1088,learned_density="768-64-1_variable_CIF",quantity_target="clamped_2.5x_train_character_count_0.65–1.35_base",quantity_lambda=.2,smoke=smoke)
    conf=a.run/"config.json";encoded=json.dumps(cfg,sort_keys=True)
    if conf.exists():assert conf.read_text()==encoded
    else:conf.write_text(encoded)
    def digest(module):
        h=hashlib.sha256()
        for name,v in module.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    bridge_sha=digest(bridge);proj_sha=digest(q.proj)
    assert not any(v.requires_grad for v in q.proj.parameters())
    def frozen():
        assert digest(bridge)==bridge_sha and digest(q.proj)==proj_sha
        assert all(v.grad is None for v in q.model.parameters()) and all(v.grad is None for v in bridge.parameters())
    def save(obj,dst):
        tmp=dst.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(dst)
    final=a.run/"density-final.pt";latest=a.run/"density-latest.pt"
    real=[x for x in spec["rows"] if x["row"]["condition"]=="real"];still=[x for x in spec["rows"] if x["row"]["condition"]=="still"]
    assert len(real)==512 and len(still)==16
    order=[]
    for epoch in range(2):
        ep=real+still*2;random.Random(spec["seed"]+epoch).shuffle(ep);order+=ep
    assert len(order)==1088
    def train_step(item,opt,update=True):
        guard(a.run);row=item["row"];fp=root/item["feature"];assert sha(fp)==item["feature_sha"]
        d=torch.load(fp,map_location="cpu",weights_only=True);assert d["index"]==row["index"] and d["f"].shape==(1,d["frames"],768)
        f=d["f"].float().to(device);assert torch.isfinite(f).all()
        ids=q.tok.encode(normalize(row["ref"]),add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=device)
        density=head(f);z=q.proj(bridge(f,density));context=torch.cat((q.pre,z,q.suf,q.embed(ids[:-1])),dim=1)
        l=q.model(inputs_embeds=context,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
        assert l.shape[0]==len(ids)
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        def avg(v):return (v*w).sum()/w.sum()
        ce=avg(F.cross_entropy(l,y,reduction="none"));kd=l.new_zeros(())
        if row["condition"]=="real":
            path=root/item["teacher"];assert sha(path)==item["teacher_sha"]
            d=torch.load(path,map_location="cpu",weights_only=True)
            assert d["index"]==row["index"] and d["id"]==row["id"] and torch.equal(y.cpu(),d["ids"])
            assert d["top"].shape==(len(ids),64) and d["p"].shape==(len(ids),65) and torch.isfinite(d["p"]).all() and (d["p"]>=0).all() and torch.allclose(d["p"].sum(-1),torch.ones(len(ids)),atol=1e-4)
            top=F.log_softmax(l/2,dim=-1).gather(-1,d["top"].to(device));tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log();prob=d["p"].to(device)
            kd=4*avg((prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1));loss=ce+.3*kd
        else:loss=.5*ce
        reg=(density.log()-density.log().mean()).square().mean()
        base_n=base_count(f.shape[1]);target_n=max(.65*base_n,min(1.35*base_n,2.5*len(normalize(row["ref"])))) if row["condition"]=="real" else .65*base_n
        qty=F.smooth_l1_loss(quantity(density,base_n)/base_n,density.new_tensor(target_n/base_n))
        loss=loss+.02*reg+.2*qty
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        g=nn.utils.clip_grad_norm_(head.parameters(),1.);assert torch.isfinite(g)
        if update:opt.step()
        return float(ce),float(kd),float(g),float(reg),float(qty)
    if not final.exists():
        assert not a.full
        head.train();opt=torch.optim.AdamW(head.parameters(),lr=spec["lr"],weight_decay=.01,foreach=False)
        start=0
        if latest.exists():
            d=torch.load(latest,map_location="cpu",weights_only=True);assert d["config"]==cfg
            head.load_state_dict(d["head"],strict=True);assert digest(head)==d["head_sha"];opt.load_state_dict(d["opt"]);start=d["n"];del d
        else:
            first=digest(head)
            b=torch.load(root/real[0]["feature"],map_location="cpu",weights_only=True)["f"].float().to(device)
            with torch.no_grad():
                den=head(b);assert count(den,base_count(b.shape[1]))==base_count(b.shape[1])
                assert bridge(b,den).shape==bridge(b).shape and torch.isfinite(bridge(b,den)).all()
            del b
            a1=train_step(real[0],opt);assert a1[2]>0 and digest(head)!=first;frozen()
            a2=train_step(still[0],opt);frozen();print("GRADIENT_SMOKE",a1,a2,flush=True)
            head.load_state_dict(initial);opt=torch.optim.AdamW(head.parameters(),lr=spec["lr"],weight_decay=.01,foreach=False)
        for n in range(start,len(order)):
            metrics=train_step(order[n],opt)
            if (n+1)%16==0 or n==0:print("TRAIN",n+1,len(order),metrics,guard(a.run),flush=True);torch.mps.empty_cache()
            if (n+1)%32==0 or n+1==len(order):
                frozen();save(dict(n=n+1,config=cfg,head=head.state_dict(),head_sha=digest(head),opt=opt.state_dict()),latest)
        save(dict(n=len(order),config=cfg,head=head.state_dict(),head_sha=digest(head)),final);del opt
        print("TRAIN_COMPLETE",sha(final),flush=True)
    d=torch.load(final,map_location="cpu",weights_only=True);assert d["config"]==cfg and d["n"]==1088
    head.load_state_dict(d["head"],strict=True);assert digest(head)==d["head_sha"];del d
    head.eval().requires_grad_(False);frozen();torch.mps.empty_cache()
    csha=sha(final)
    if a.full:
        verified=json.loads((a.run/"pilot-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["qualified"]
    out=a.run/"results";out.mkdir(exist_ok=True)
    def decode(f,lp,row,adaptive):
        z=q.proj(bridge(f,head(f) if adaptive else None));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();t=time.monotonic()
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
            if k in smoke:
                control=decode(x,lp,r,False);assert not differences(control,baseline["output"]),(k,differences(control,baseline["output"]))
            adaptive=decode(x,lp,r,True);adaptive["visual_tokens"]=count(head(x),base_count(x.shape[1]));adaptive["base_visual_tokens"]=base_count(x.shape[1])
            res=dict(checkpoint_sha=csha,index=k,id=r["id"],condition=r["condition"],tag=r["tag"],ref_n=len(r["ref"]),baseline_sha=sha(rp),feature_sha=rec["feature_sha"],config=cfg,control=control,adaptive=adaptive)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(res,ensure_ascii=False));tmp.replace(dst)
            print("DENSITY",len(list(out.glob("*.json"))),k,baseline["output"]["edits"],adaptive["edits"],adaptive["finished"],flush=True);torch.mps.empty_cache()
    assert len(list(out.glob("*.json")))==(647 if a.full else 49);print("COMPLETE",flush=True)
if __name__=="__main__":main()
