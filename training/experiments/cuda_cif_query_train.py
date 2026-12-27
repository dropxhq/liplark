"""Exp63: common frozen CIF count with pooled-vs-full memory; matched bridge training."""
from training.storage import save_checkpoint
import argparse,hashlib,importlib.util,json,os,pathlib,time,random
from training.evaluation.cuda_native_runtime import CudaGuard,load_qwen
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose
from training.experiments.recrop_scale_ctc import write
from training.experiments.projector_copy_teacher import MODEL
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["A","B"],required=True);p.add_argument("--phase",choices=["smoke","train"],required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;resource=CudaGuard(a.run);resource(True)
    def guard(run,start=False):return resource(start)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.cuda.is_available();device=torch.device("cuda:0");torch.set_float32_matmul_precision("highest")
    old=a.run.parent/"visual-bridge-transfer-20261227";root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";mf=ref/"manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pr=m["provenance"];rows=m["rows"];source=a.run.parent/"crop-parity-fixed647-20261225";fm=old/"dev-feature-manifest.json";fmh=sha(fm);cache=json.loads((old/"cache-verified.json").read_text());assert cache["state"]=="verified" and cache["dev_sha"]==fmh
    best=json.loads((source/"qwen-verified-summary.json").read_text());assert best["state"]=="verified" and best["metrics"]["real"]["new"]["edits"]==10575
    fr={r["index"]:r for r in json.loads(fm.read_text())["rows"]};assert len(fr)==647
    qdir=root/"balanced-scale-8192-20261223";bridge_path=qdir/"expanded_final.pt";historical_path=qdir/"control_final.pt";tok_path=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth"
    assert sha(historical_path)==pr["bridge_sha"] and sha(bridge_path)=="c77482b3c34ba5c644ea7df26fbbd75d0c1a852eadb9f40965d921ddf51e65d6" and sha(tok_path)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"] and sha(root/"model/model.safetensors")==MODEL
    specpath=a.run.parent/"bridge-multiepoch-20261226/train-manifest.json";ms=sha(specpath);spec=json.loads(specpath.read_text());assert ms==cache["train_sha"];fitmf=old/"fit-feature-manifest.json";assert sha(fitmf)==cache["fit_sha"];fresh={v["index"]:v for v in json.loads(fitmf.read_text())["rows"]};assert len(fresh)==6168
    assert spec["state"]=="verified" and spec["warm_sha"]==sha(bridge_path) and spec["tokenizer_sha"]==sha(tok_path)
    assert spec["split_manifest"]==sha(root/"speaker-invariant-20261225/manifest.json")=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    assert spec["diagnostic_manifest"]==sha(a.run.parent/"domain-diagnostic-20261226/manifest.json")=="796f0f2e427a26dd0d93249069b21a3f2ccb685da0f4dd71e808e99114b485ce"
    fit=set(json.loads((root/"speaker-invariant-20261225/manifest.json").read_text())["split_speakers"]["fit"])
    assert len(spec["rows"])==6168 and all(x["row"]["split"]=="train" and x["row"]["id"].split("_")[0] in fit for x in spec["rows"])
    real=[x for x in spec["rows"] if x["row"]["condition"]=="real"];still=[x for x in spec["rows"] if x["row"]["condition"]=="still"];assert len(real)==6144 and len(still)==24
    nreal=3072;epochs=2;repeats=4
    real=real[:nreal];order=[]
    for epoch in range(epochs):
        ep=real+still*repeats;random.Random(630127+epoch).shuffle(ep);order+=ep
    assert len(order)==6336
    vc=root/"visual-deep-scale-20261226/B-train-final.pt";assert sha(vc)==cache["visual_sha"];ns=torch.load(vc,map_location="cpu",weights_only=True,mmap=True);assert ns["n"]==41472 and ns["config"]["depth"]==4;weight=ns["head"]["weight"].clone().float();bias=ns["head"]["bias"].clone().float();del ns;assert weight.shape==(len(m["chars"]),768)
    q=load_qwen(root/"model");assert not any(x.requires_grad for x in q.model.parameters())
    from training.experiments.cif_query import Count,CIFQueryBridge
    warm=old/"B-final.pt";assert sha(warm)=="a9632db82e8bbc29103eae8f81805c68cc711fe524f45bc161c011f78f336094"
    cp=a.run/"count.pt";count_verified=json.loads((a.run/"count-verified.json").read_text());assert count_verified["checkpoint_sha"]==sha(cp) and count_verified["fit_sha"]==sha(fitmf) and count_verified["steps"]==1024
    torch.manual_seed(630127);count=Count();count.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["count"],strict=True)
    bridge=CIFQueryBridge(a.arm,count,weight,bias)
    ck=torch.load(warm,map_location="cpu",weights_only=True);assert ck["n"]==12672
    missing,unexpected=bridge.load_state_dict(ck["bridge"],strict=False);assert not unexpected and all(k.startswith(("count.","cross.","qnorm.","knorm.")) for k in missing);del ck
    bridge.to(device);bridge.count.requires_grad_(False)
    assert sum(v.numel() for v in bridge.parameters() if v.requires_grad)>3285888
    pilot=choose(rows);assert len(pilot)==49
    cfg=dict(device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),dtype="float32",visual_sha=sha(vc),fit_sha=sha(fitmf),arm=a.arm,source_manifest_sha=mh,feature_manifest_sha=fmh,bridge_sha=sha(warm),count_sha=sha(cp),memory=a.arm,trainable_params=sum(v.numel() for v in bridge.parameters() if v.requires_grad),historical_sha=pr["bridge_sha"],model_sha=MODEL,beta=.3,width=4,k=16,max_decode=96,train_manifest_sha=ms,train_steps=6336,seed=630127,nreal=nreal,epochs=epochs,static_repeats=repeats,lr=2e-5,kd=.3,temperature=2.,confidence="uniform",pilot=pilot)
    final=a.run/f"{a.arm}-final.pt";latest=a.run/f"{a.arm}-latest.pt"
    def digest(module):
        h=hashlib.sha256()
        for name,v in module.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    orig=digest(bridge);proj_sha=digest(q.proj)
    def frozen():
        assert digest(q.proj)==proj_sha and all(v.grad is None for v in q.model.parameters()) and digest(bridge.count)==count_sha and all(v.grad is None for v in bridge.count.parameters())
    def save(path,n,optim=False):
        o=dict(n=n,config=cfg,bridge={k:v.detach().cpu() for k,v in bridge.state_dict().items()},bridge_weight_sha=digest(bridge))
        if optim:o["opt"]=opt.state_dict()
        save_checkpoint(o,path)
    def restore(path,optim=False):
        d=torch.load(path,map_location="cpu",weights_only=True);assert d["config"]==cfg
        bridge.load_state_dict(d["bridge"],strict=True);assert digest(bridge)==d["bridge_weight_sha"]
        if optim:opt.load_state_dict(d["opt"])
        return d["n"]
    bridge.train().requires_grad_(True);bridge.count.requires_grad_(False);count_sha=digest(bridge.count);opt=torch.optim.AdamW([v for v in bridge.parameters() if v.requires_grad],lr=cfg["lr"],weight_decay=.01,foreach=False)
    smoke=a.phase=="smoke";start=0
    if smoke:order=order[:96]+still[:4];assert len(order)==100
    elif final.exists():assert restore(final)==6336;return
    elif latest.exists():start=restore(latest,True)
    for n in range(start,len(order)):
        guard(a.run);item=order[n];row=item["row"];new=fresh[row["index"]];assert new["id"]==row["id"] and new["condition"]==row["condition"] and new["frames"]==item["frames"];fp=old/"fit-features"/f'{row["index"]:04d}.pt';assert sha(fp)==new["feature_sha"];d=torch.load(fp,map_location="cpu",weights_only=True);assert d["index"]==row["index"] and d["f"].shape==(1,d["frames"],768)
        f=d["f"].float().to(device);ids=q.tok.encode(normalize(row["ref"]),add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=device)
        z=q.proj(bridge(f));context=torch.cat((q.pre,z,q.suf,q.embed(ids[:-1])),dim=1);l=q.model(inputs_embeds=context,use_cache=False,logits_to_keep=len(ids)).logits[0].float();assert l.shape[0]==len(ids)
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        ce=(F.cross_entropy(l,y,reduction="none")*w).sum()/w.sum();kd=l.new_zeros(())
        if row["condition"]=="real":
            fp=root/item["teacher"];assert sha(fp)==item["teacher_sha"];d=torch.load(fp,map_location="cpu",weights_only=True);assert d["index"]==row["index"] and d["id"]==row["id"] and torch.equal(y.cpu(),d["ids"])
            topids=d["top"].to(device);prob=d["p"].to(device);assert topids.shape==(len(ids),64) and prob.shape==(len(ids),65) and torch.isfinite(prob).all() and (prob>=0).all() and torch.allclose(prob.sum(-1),torch.ones_like(w),atol=1e-4)
            top=F.log_softmax(l/2,dim=-1).gather(-1,topids);tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log()
            per=4*(prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1)
            kw=w
            kd=(per*kw).sum()/w.sum();loss=ce+.3*kd
        else:loss=.5*ce
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();g=nn.utils.clip_grad_norm_(bridge.parameters(),1.);assert torch.isfinite(g) and float(g)>0
        assert all(v.grad is None for v in q.model.parameters())
        previous=digest(bridge) if smoke else None;opt.step()
        if smoke:
            assert digest(bridge)!=previous and digest(bridge)!=orig and bridge.cross.in_proj_weight.grad is not None and float(bridge.cross.in_proj_weight.grad.abs().sum())>0;frozen()
            assert bridge.metrics["memory"]==(bridge.metrics["count"] if a.arm=="A" else bridge.metrics["frames"]) and bridge.metrics["relative_delta"]>0
        if smoke or (n+1)%16==0:print("TRAIN",a.arm,n+1,len(order),float(ce.detach()),float(kd.detach()),float(g),bridge.metrics,resource.metrics,flush=True);torch.cuda.empty_cache()
        if not smoke and ((n+1)%32==0 or n+1==len(order)):frozen();save(latest,n+1,True)
    if not smoke:assert digest(bridge)!=orig;save(final,len(order))
    else:write(a.run/f"{a.arm}-smoke-result.json",dict(state="passed",steps=len(order),config=cfg,initial_sha=orig,final_sha=digest(bridge),metrics=bridge.metrics,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
    frozen();print("SMOKE PASS" if smoke else "TRAIN COMPLETE",a.arm,flush=True)
if __name__=="__main__":main()
