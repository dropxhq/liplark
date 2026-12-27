"""Exp53: capacity-matched mouth-motion vs complementary lower-face motion residual."""
from training.storage import save_checkpoint
import argparse,collections,csv,hashlib,json,os,pathlib,random,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha

def write(p,o):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True));t.replace(p)
def refsha(t):return hashlib.sha256(t.encode()).hexdigest()
def sources(run):
    p=run.parent;pix=p/"lower-face-pixels-20261226";ctc=p/"scale-recrop-ctc-20261226/manifest.json";v=json.loads((pix/"verified-summary.json").read_text())
    assert v["state"]=="verified" and sha(pix/"summary.json")==v["summary_sha"] and sha(pix/"eligible-pixel-manifest.json")==v["eligible_sha"]
    assert sha(ctc)=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f"
    return pix,ctc,v
def preflight(data,run):
    pix,ctc,v=sources(run);m=json.loads(ctc.read_text());eligible={x["id"]:x for x in json.loads((pix/"eligible-pixel-manifest.json").read_text())["rows"]};allpix={x["id"]:x for x in json.loads((pix/"summary.json").read_text())["samples"]}
    train=[dict(x,pixel_sha=eligible[x["id"]]["pixel_sha"]) for x in m["train"] if x["condition"]=="real" and x["id"] in eligible]
    assert len(train)>=800 and len({x["speaker"] for x in train})>=80
    import numpy as np
    people=collections.defaultdict(list)
    for x in train:people[x["speaker"]].append(x)
    order=sorted(people);random.Random(530126).shuffle(order);still=[]
    for sp in order:
        for x in sorted(people[sp],key=lambda x:x["id"]):
            with np.load(pix/(x["id"]+".npz"),allow_pickle=False) as z:good=bool(z["valid"][0])
            if good:still.append(dict(x,condition="still",frames=75,ref_sha=refsha(""),ref_chars=0));break
        if len(still)==32:break
    assert len(still)==32
    dev=[dict(x,pixel_sha=allpix[x["id"]]["pixel_sha"]) for x in m["dev"]]
    assert len(dev)==553 and not set(people)&{x["speaker"] for x in dev}
    conf=dict(pixel_summary_sha=v["summary_sha"],eligible_sha=v["eligible_sha"],base_manifest_sha=sha(ctc),native_sha=m["native_sha"],enhanced_sha=m["enhanced_sha"],seed=530126,train=train+still,dev=dev,steps=len(train),static_checks=32,fit_speakers=len(people),lr=.0003,reg=.02)
    path=run/"manifest.json"
    if path.exists():assert json.loads(path.read_text())==conf
    else:write(path,conf)
    print("MANIFEST",sha(path),len(train),len(people),len(dev),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["A","B"]);p.add_argument("--phase",choices=["preflight","smoke","train","dev"],required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    if a.phase=="preflight":preflight(a.data,a.run);return
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0" and a.arm
    pix,base,v=sources(a.run);root=a.data/"qwen-asr-vision";mp=a.run.parent/"scale-fit-recrops-20261226";dp=a.run.parent/"crop-parity-fixed647-20261225";mf=a.run/"manifest.json";m=json.loads(mf.read_text());assert m["pixel_summary_sha"]==v["summary_sha"] and m["eligible_sha"]==v["eligible_sha"] and m["base_manifest_sha"]==sha(base)
    srcmanifest=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(srcmanifest)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";refm=json.loads(srcmanifest.read_text())
    native=a.data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";assert sha(native)==m["native_sha"] and sha(delta)==m["enhanced_sha"]
    import torch, numpy as np,yaml
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(m["seed"]);assert torch.backends.mps.is_available();device=torch.device("mps")
    src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (src/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"];assert chars==refm["chars"];charid={c:i for i,c in enumerate(chars)}
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    enc=model.encoder;head=model.ctc.ctc_lo;vp=dict(enc.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(enc.encoders)-2,len(enc.encoders))))}
    with torch.no_grad():
        for k,x in ck["vision"].items():vp[k].copy_(x)
    del ck,vp,model;enc.eval().requires_grad_(False).to(device);head.eval().requires_grad_(False).to(device)
    class Motion(nn.Module):
        def __init__(self):
            super().__init__()
            self.spatial=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GroupNorm(4,16),nn.GELU(),nn.Conv2d(16,32,3,2,1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.GELU(),nn.AdaptiveAvgPool2d((3,3)))
            self.lin=nn.Sequential(nn.Linear(576,128),nn.LayerNorm(128),nn.GELU());self.temporal=nn.Conv1d(128,128,5,padding=2);self.out=nn.Linear(128,768)
            nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        def forward(self,x,v):
            # Signed pixel differences, only consecutive valid observations. Gate again after temporal mixing.
            d=torch.cat((torch.zeros_like(x[:1]),x[1:]-x[:-1]),0)
            keep=torch.cat((torch.zeros_like(v[:1]),v[1:]&v[:-1]),0)
            d=d*keep[:,None,None,None];return self.forward_delta(d,keep)
        def forward_delta(self,d,keep):
            active=keep&(d.abs().amax(dim=(1,2,3))>0)
            d=F.avg_pool2d(d,2)
            y=self.lin(self.spatial(d).flatten(1));y=y+F.gelu(self.temporal(y.T[None])[0].T);return self.out(y)[None]*active[None,:,None]
    branch=Motion().to(device);opt=torch.optim.AdamW(branch.parameters(),lr=m["lr"],weight_decay=.01,foreach=False)
    nparams=sum(x.numel() for x in branch.parameters());cfg=dict(manifest=sha(mf),arm=a.arm,steps=m["steps"],seed=m["seed"],lr=m["lr"],reg=m["reg"],params=nparams,branch="motion-cnn-16-32-64-128+temporal5+zero768")
    latest=a.run/f"{a.arm}-latest.pt";final=a.run/f"{a.arm}-final.pt"
    def save(path,n,optim=False):
        o=dict(config=cfg,n=n,branch={k:v.detach().cpu() for k,v in branch.state_dict().items()})
        if optim:o["opt"]=opt.state_dict()
        save_checkpoint(o,path)
    def restore(path,optim=False):
        s=torch.load(path,weights_only=True,map_location="cpu");assert s["config"]==cfg;branch.load_state_dict(s["branch"])
        if optim:opt.load_state_dict(s["opt"])
        return s["n"]
    trainids={r["id"] for r in m["train"]};devrefs={r["index"]:r["ref"] for r in refm["rows"]}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in trainids}
    def ref(r,isdev):return devrefs[r["index"]] if isdev else texts[r["id"]] if r["condition"]=="real" else ""
    def get(r,isdev):
        path=(dp if isdev else mp)/(r["id"]+".npz");pp=pix/(r["id"]+".npz");assert sha(path)==r["npz_sha"] and sha(pp)==r["pixel_sha"]
        with np.load(path,allow_pickle=False) as z:mouth=z["raw"]
        with np.load(pp,allow_pickle=False) as z:face=z["pixels"];valid=z["valid"]
        n=r["frames"]
        if r["condition"]=="still":mouth=np.repeat(mouth[:1],75,0);face=np.repeat(face[:1],75,0);valid=np.repeat(valid[:1],75,0)
        else:mouth,face,valid=mouth[:n],face[:n],valid[:n]
        assert mouth.shape==(n,88,88) and face.shape==(n,96,96) and valid.shape==(n,)
        mout=torch.from_numpy(mouth.copy()).float().div_(255).to(device);vis=torch.from_numpy(face.copy()).float().div_(255).to(device)[:,None];vv=torch.from_numpy(valid.copy()).to(device)
        if a.arm=="A":vis=F.interpolate(mout[:,None],size=(96,96),mode="bilinear",align_corners=False)
        with torch.no_grad():f,_=enc(mout.sub(.421).div(.165)[None,:,None],None)
        assert f.shape==(1,n,768) and torch.isfinite(f).all();return f,vis,vv
    def pred(f):
        ix=F.linear(f.float().cpu(),head.weight.detach().float().cpu(),head.bias.detach().float().cpu())[0].argmax(-1).unique_consecutive().tolist();return normalize("".join(chars[k] for k in ix if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
    if a.phase=="dev":
        assert restore(final)==m["steps"];out=a.run/f"{a.arm}-dev";out.mkdir(exist_ok=True)
        with torch.inference_mode():
            for j,r in enumerate(m["dev"]):
                guard(a.run);fn=out/(f'{r["index"]:04d}.json')
                if fn.exists():assert json.loads(fn.read_text())["config"]==cfg;continue
                t=ref(r,True);assert refsha(t)==r["ref_sha"];f,x,vv=get(r,True);res=branch(x,vv);variants={"aligned":pred(f+res),"zero":pred(f)}
                if a.arm=="B":
                    d=torch.cat((torch.zeros_like(x[:1]),x[1:]-x[:-1]),0);keep=torch.cat((torch.zeros_like(vv[:1]),vv[1:]&vv[:-1]),0);d=d*keep[:,None,None,None]
                    perm=torch.tensor(np.random.default_rng(530127).permutation(len(d)),device=device);variants["shuffle"]=pred(f+branch.forward_delta(d[perm],keep[perm]))
                assert variants["zero"]==r["historical_ctc"],(r["index"],variants["zero"],r["historical_ctc"])
                if r["condition"]=="still":assert torch.count_nonzero(res)==0 and len(set(variants.values()))==1
                write(fn,dict(index=r["index"],condition=r["condition"],speaker=r["speaker"],ref_sha=r["ref_sha"],ref_chars=len(t),pred=variants,edits={k:edit_distance(t,q) for k,q in variants.items()},config=cfg))
                if (j+1)%16==0:print("DEV",a.arm,j+1,flush=True);torch.mps.empty_cache()
        return
    order=[r for r in m["train"] if r["condition"]=="real"];random.Random(m["seed"]).shuffle(order);st=[r for r in m["train"] if r["condition"]=="still"];smoke=a.phase=="smoke"
    if smoke:order=order[:2];st=st[:1]
    if not smoke and final.exists():assert restore(final)==m["steps"];return
    start=restore(latest,True) if not smoke and latest.exists() else 0
    for j in range(start,len(order)):
        guard(a.run);r=order[j];t=ref(r,False);assert refsha(t)==r["ref_sha"];opt.zero_grad(set_to_none=True);f,x,vv=get(r,False);res=branch(x,vv);target=[charid.get(c,charid["<unk>"]) for c in t]
        if j==0:assert torch.count_nonzero(res)==0
        lp=head(f+res).float().log_softmax(-1);loss=F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(target),torch.tensor([lp.shape[1]]),torch.tensor([len(target)]),blank=0,zero_infinity=False).to(device)+m["reg"]*res.square().mean()
        assert torch.isfinite(loss);loss.backward();assert all(q.grad is None for q in enc.parameters()) and all(q.grad is None for q in head.parameters())
        norm=torch.nn.utils.clip_grad_norm_(branch.parameters(),1.);assert torch.isfinite(norm) and float(norm)>0
        if smoke:
            sub=branch.out if j==0 else branch.spatial;q=next(q for q in sub.parameters() if q.grad is not None and float(q.grad.norm())>0);old=q.detach().clone()
        opt.step()
        if smoke:assert not torch.equal(old,q)
        if smoke or (j+1)%16==0:print("TRAIN",a.arm,j+1,len(order),float(loss.detach()),float(norm),flush=True);torch.mps.empty_cache()
        if not smoke and ((j+1)%32==0 or j+1==len(order)):save(latest,j+1,True)
    for r in st:
        guard(a.run);f,x,vv=get(r,False);assert torch.count_nonzero(branch(x,vv))==0
    if not smoke:save(final,len(order))
    print("SMOKE PASS" if smoke else "TRAIN COMPLETE",a.arm,nparams,"static_checks",len(st),flush=True)
if __name__=="__main__":main()
