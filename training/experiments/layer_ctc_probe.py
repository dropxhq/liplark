"""Exp54: matched linear character CTC probes of frozen CNVSRC layers 4,8,12."""
from training.storage import save_checkpoint
import argparse,collections,csv,hashlib,json,os,pathlib,random,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.experiments.recrop_scale_ctc import write,refsha

KEYS=("L4","L8","L12")
def preflight(data,run):
    src=run.parent/"scale-recrop-ctc-20261226/manifest.json"
    assert sha(src)=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f"
    base=json.loads(src.read_text())
    assert len(base["train"])==1314 and len(base["dev"])==553
    assert len({x["speaker"] for x in base["train"]})==110
    assert not {x["speaker"] for x in base["train"]}&{x["speaker"] for x in base["dev"]}
    assert sum(x["ref_chars"] for x in base["dev"])==19730
    conf=dict(base_sha=sha(src),native_sha=base["native_sha"],enhanced_sha=base["enhanced_sha"],seed=540126,train=base["train"],dev=base["dev"],epochs=2,steps=2628,lr=.0005,static_loss=.5,layers=list(KEYS))
    p=run/"manifest.json"
    if p.exists():assert json.loads(p.read_text())==conf
    else:write(p,conf)
    print("MANIFEST",sha(p),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--phase",choices=["preflight","smoke","train","dev"],required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    if a.phase=="preflight":preflight(a.data,a.run);return
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    import torch,numpy as np,yaml
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    preflight(a.data,a.run);mf=a.run/"manifest.json";m=json.loads(mf.read_text());root=a.data/"qwen-asr-vision"
    mp=a.run.parent/"scale-fit-recrops-20261226";dp=a.run.parent/"crop-parity-fixed647-20261225"
    pm=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(pm)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";rm=json.loads(pm.read_text())
    native=a.data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";assert sha(native)==m["native_sha"] and sha(delta)==m["enhanced_sha"]
    src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (src/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"];assert chars==rm["chars"];charid={c:i for i,c in enumerate(chars)}
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    enc=model.encoder;native_head=model.ctc.ctc_lo;vp=dict(enc.named_parameters());assert len(enc.encoders)==12 and set(ck["vision"])=={k for k in vp if k.startswith(("encoders.10.","encoders.11."))}
    with torch.no_grad():
        for k,x in ck["vision"].items():vp[k].copy_(x)
    del ck,vp,model
    enc.eval().requires_grad_(False).to(device);native_head.eval().requires_grad_(False).cpu()
    captured={}
    def hook(key):
        def f(_,inp,out):
            x=out[0];captured[key]=(x[0] if isinstance(x,tuple) else x).detach()
        return f
    for key,idx in [("L4",3),("L8",7)]:enc.encoders[idx].register_forward_hook(hook(key))
    # Use non-affine LayerNorm for all arms, and matched random linear heads.
    torch.manual_seed(m["seed"])
    initial=nn.Linear(768,len(chars));heads=nn.ModuleDict({k:nn.Sequential(nn.LayerNorm(768,elementwise_affine=False),nn.Linear(768,len(chars))) for k in KEYS})
    for h in heads.values():h[1].load_state_dict(initial.state_dict())
    del initial
    heads.to(device);opts={k:torch.optim.AdamW(heads[k].parameters(),lr=m["lr"],weight_decay=.01,foreach=False) for k in KEYS}
    cfg=dict(manifest=sha(mf),layers=list(KEYS),steps=m["steps"],seed=m["seed"],lr=m["lr"],params_per_head=sum(p.numel() for p in heads["L4"].parameters()),initialization="shared_random_linear_nonaffine_layernorm",static_loss=m["static_loss"])
    latest=a.run/"latest.pt";final=a.run/"final.pt"
    def save(path,n,optim=False):
        o=dict(config=cfg,n=n,heads={k:v.detach().cpu() for k,v in heads.state_dict().items()})
        if optim:o["opts"]={k:o.state_dict() for k,o in opts.items()}
        save_checkpoint(o,path)
    def restore(path,optim=False):
        s=torch.load(path,weights_only=True,map_location="cpu");assert s["config"]==cfg;heads.load_state_dict(s["heads"])
        if optim:
            for k,o in opts.items():o.load_state_dict(s["opts"][k])
        return s["n"]
    ids={r["id"] for r in m["train"]};devrefs={r["index"]:r["ref"] for r in rm["rows"]}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    def ref(r,dev=False):return devrefs[r["index"]] if dev else texts[r["id"]] if r["condition"]=="real" else ""
    @torch.no_grad()
    def feature(r,dev=False):
        fn=(dp if dev else mp)/(r["id"]+".npz");assert sha(fn)==r["npz_sha"]
        with np.load(fn,allow_pickle=False) as z:arr=z["raw"]
        n=r["frames"];arr=np.repeat(arr[:1],75,0) if r["condition"]=="still" else arr[:n];assert arr.shape==(n,88,88)
        captured.clear();x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
        captured["L12"],_=enc(x,None)
        assert set(captured)==set(KEYS) and all(x.shape==(1,n,768) and torch.isfinite(x).all() for x in captured.values())
        return captured.copy()
    def pred(logits):
        ix=logits[0].argmax(-1).unique_consecutive().tolist()
        return normalize("".join(chars[k] for k in ix if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
    if a.phase=="dev":
        assert restore(final)==m["steps"];out=a.run/"dev";out.mkdir(exist_ok=True)
        with torch.inference_mode():
            for j,r in enumerate(m["dev"]):
                guard(a.run);fn=out/f'{r["index"]:04d}.json'
                if fn.exists():assert json.loads(fn.read_text())["config"]==cfg;continue
                t=ref(r,True);assert refsha(t)==r["ref_sha"];f=feature(r,True)
                preds={k:pred(heads[k](f[k]).cpu()) for k in KEYS};preds["native"]=pred(native_head(f["L12"].cpu()));assert preds["native"]==r["historical_ctc"]
                write(fn,dict(index=r["index"],condition=r["condition"],speaker=r["speaker"],ref_sha=r["ref_sha"],ref_chars=len(t),pred=preds,edits={k:edit_distance(t,q) for k,q in preds.items()},config=cfg))
                if (j+1)%16==0:print("DEV",j+1,flush=True);torch.mps.empty_cache()
        return
    order=[]
    for ep in range(m["epochs"]):
        rows=m["train"].copy();random.Random(m["seed"]+ep).shuffle(rows);order.extend(rows)
    smoke=a.phase=="smoke"
    if smoke:order=[next(r for r in order if r["condition"]=="real"),next(r for r in order if r["condition"]=="still")]
    if not smoke and final.exists():assert restore(final)==m["steps"];return
    start=restore(latest,True) if not smoke and latest.exists() else 0
    assert smoke or len(order)==m["steps"]
    for j in range(start,len(order)):
        guard(a.run);r=order[j];t=ref(r);assert refsha(t)==r["ref_sha"];f=feature(r);target=[charid.get(c,charid["<unk>"]) for c in t];logs={}
        for k in KEYS:
            opt=opts[k];h=heads[k];opt.zero_grad(set_to_none=True);lp=h(f[k]).float().log_softmax(-1)
            loss=F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(target),torch.tensor([lp.shape[1]]),torch.tensor([len(target)]),blank=0,zero_infinity=False).to(device) if target else -.5*lp[0,:,0].mean()
            assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(h.parameters(),1.);assert torch.isfinite(norm) and float(norm)>0
            if smoke:old=h[1].weight.detach().clone()
            opt.step()
            if smoke:assert not torch.equal(old,h[1].weight)
            logs[k]=float(loss.detach())
        assert all(q.grad is None for q in enc.parameters())
        if smoke or (j+1)%16==0:print("TRAIN",j+1,len(order),logs,flush=True);torch.mps.empty_cache()
        if not smoke and ((j+1)%32==0 or j+1==len(order)):save(latest,j+1,True)
    if not smoke:save(final,len(order))
    print("SMOKE PASS" if smoke else "TRAIN COMPLETE",cfg,flush=True)
if __name__=="__main__":main()
