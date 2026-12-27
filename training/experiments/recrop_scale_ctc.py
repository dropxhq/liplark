"""Exp52: matched fit-only crop domain A/B, initialized from exact Exp39 vision & native CTC."""
from training.storage import save_checkpoint
import argparse,collections,csv,hashlib,json,os,pathlib,random,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha

def write(p,o):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True));t.replace(p)
def refsha(t):return hashlib.sha256(t.encode()).hexdigest()
def inputs(data,run):
    root=data/"qwen-asr-vision";src=run.parent/"scale-fit-recrops-20261226";dev=run.parent/"crop-parity-fixed647-20261225"
    eligible=src/"eligible-fit-manifest.json";v=json.loads((src/"verified-summary.json").read_text());assert v["state"]=="verified" and sha(eligible)==v["eligible_manifest_sha"]=="fa0ade37156d23b22aa9a035c07f49454e42459bf8016780ff32d632f103fffa"
    m=json.loads((root/"ctc-prefix-fusion-20261224/manifest.json").read_text());p=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(p)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    fm=dev/"recrop-feature-manifest.json";assert sha(fm)==json.loads((dev/"feature-verified-summary.json").read_text())["feature_manifest_sha"]
    return root,src,dev,eligible,v,m,fm
def preflight(data,run):
    root,src,dev,e,v,m,fm=inputs(data,run)
    selected=json.loads(e.read_text())["rows"];assert len(selected)==1282
    w={x["id"]:x for x in selected}
    with (data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:x["TEXT"] for x in csv.DictReader(f) if x["ID"] in w}
    assert set(texts)==set(w)
    split=json.loads((root/"speaker-invariant-20261225/manifest.json").read_text())["split_speakers"];assert {x["speaker"] for x in selected}<=set(split["fit"])
    charid={c:i for i,c in enumerate(m["chars"])};rows=[];rejected=[]
    for i,x in w.items():
        assert refsha(texts[i])==x["text_sha"]
        t=normalize(texts[i]);n=min(x["raw_frames"],x["official_frames"]);ct=[charid.get(c,charid["<unk>"]) for c in t]
        if not t or n<len(ct)+sum(x==y for x,y in zip(ct,ct[1:])):
            rejected.append(i);continue
        rows.append(dict(id=i,speaker=x["speaker"],ref_sha=refsha(t),ref_chars=len(t),condition="real",frames=n,npz_sha=x["npz_sha256"]))
    assert len({r["speaker"] for r in rows})>=80
    by=collections.defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    people=sorted(by);random.Random(520126).shuffle(people);still=[]
    import numpy as np
    for sp in people:
        if len(still)>=32:break
        for r in sorted(by[sp],key=lambda r:r["id"]):
            with np.load(src/(r["id"]+".npz"),allow_pickle=False) as z:good=bool(z["raw_valid"][0])
            if good:still.append(dict(r,condition="still",frames=75,ref_sha=refsha(""),ref_chars=0));break
    assert len(still)==32
    drows=[];frows={r["index"]:r for r in json.loads(fm.read_text())["rows"]}
    for r in m["rows"]:
        if r["condition"] not in ("real","still"):continue
        f=frows[r["index"]];i=r["id"].removesuffix("-still");path=dev/(i+".npz")
        if r["condition"]=="still" and (not path.exists() or not f.get("source_sha") or f.get("missing",0)):continue
        assert path.exists() and sha(path)==f["source_sha"]
        if r["condition"]=="still":
            with np.load(path,allow_pickle=False) as z:
                if not bool(z["raw_valid"][0]):continue
        drows.append(dict(id=i,index=r["index"],speaker=i.split("_")[0],condition=r["condition"],ref_sha=refsha(r["ref"]),ref_chars=len(r["ref"]),frames=f["frames"],npz_sha=f["source_sha"],historical_ctc=f["ctc_pred"]))
    assert sum(r["condition"]=="real" for r in drows)==495 and sum(r["ref_chars"] for r in drows)==19730
    assert not {r["speaker"] for r in rows}&{r["speaker"] for r in drows}
    config=dict(eligible_sha=sha(e),dev_feature_sha=sha(fm),native_sha=m["provenance"]["native_checkpoint_sha"],enhanced_sha=m["provenance"]["enhanced_checkpoint_sha"],seed=520126,train=rows+still,dev=drows,rejected_ctc_infeasible=rejected,steps=len(rows)+len(still),fit_speakers=len({r["speaker"] for r in rows}),ctc_baseline_edits=sum(edit_distance(r["ref"],frows[r["index"]]["ctc_pred"]) for r in m["rows"] if r["condition"]=="real"))
    path=run/"manifest.json"
    if path.exists():assert json.loads(path.read_text())==config
    else:write(path,config)
    print("MANIFEST",sha(path),"real",len(rows),"static",len(still),"speakers",config["fit_speakers"],"dev",len(drows),"rejected",len(rejected),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["A","B"]);p.add_argument("--phase",choices=["preflight","smoke","train","dev"],required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    if a.phase=="preflight":preflight(a.data,a.run);return
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0" and a.arm
    root,pool,dev,e,v,m,fm=inputs(a.data,a.run);mf=a.run/"manifest.json";conf=json.loads(mf.read_text());assert conf["eligible_sha"]==sha(e) and conf["dev_feature_sha"]==sha(fm)
    native=a.data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";assert sha(native)==conf["native_sha"] and sha(delta)==conf["enhanced_sha"]
    import torch,numpy as np,yaml
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(conf["seed"]);assert torch.backends.mps.is_available();device=torch.device("mps")
    source=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(source));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (source/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"];assert chars==m["chars"];charid={c:i for i,c in enumerate(chars)}
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((source/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    enc=model.encoder;head=model.ctc.ctc_lo
    vp=dict(enc.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(enc.encoders)-2,len(enc.encoders))))}
    with torch.no_grad():
        for k,x in ck["vision"].items():vp[k].copy_(x)
    del ck,vp,model
    enc.eval().requires_grad_(False).to(device);head.eval().requires_grad_(True).to(device);blocks=nn.ModuleList(list(enc.encoders)[-1:]);blocks.requires_grad_(True)
    assert sum(p.numel() for p in enc.parameters() if p.requires_grad)==14204160
    opt=torch.optim.AdamW([dict(params=head.parameters(),lr=2e-5),dict(params=blocks.parameters(),lr=5e-6)],weight_decay=.01,foreach=False)
    params=[p for g in opt.param_groups for p in g["params"]]
    cfg=dict(manifest=sha(mf),arm=a.arm,steps=conf["steps"],seed=conf["seed"],head_lr=2e-5,vision_lr=5e-6,static_loss=.5,clip=1.,weight_decay=.01)
    latest=a.run/f"{a.arm}-latest.pt";final=a.run/f"{a.arm}-final.pt"
    def save(path,n,optimizer=False):
        def cpu(mod):return {k:v.detach().cpu() for k,v in mod.state_dict().items()}
        o=dict(config=cfg,n=n,head=cpu(head),blocks=cpu(blocks))
        if optimizer:o["opt"]=opt.state_dict()
        save_checkpoint(o,path)
    def restore(path,optimizer=False):
        s=torch.load(path,weights_only=True,map_location="cpu");assert s["config"]==cfg;head.load_state_dict(s["head"]);blocks.load_state_dict(s["blocks"])
        if optimizer:opt.load_state_dict(s["opt"])
        return s["n"]
    trainids={r["id"] for r in conf["train"]};devrefs={r["index"]:r["ref"] for r in m["rows"]}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in trainids}
    def ref(r,isdev):return devrefs[r["index"]] if isdev else texts[r["id"]] if r["condition"]=="real" else ""
    def feature(r,isdev):
        path=(dev if isdev else pool)/(r["id"]+".npz");assert sha(path)==r["npz_sha"]
        with np.load(path,allow_pickle=False) as z:arr=z["raw" if isdev or a.arm=="B" else "official"]
        if r["condition"]=="still":arr=np.repeat(arr[:1],75,axis=0)
        else:arr=arr[:r["frames"]]
        assert arr.shape==(r["frames"],88,88)
        x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
        f,_=enc(x,None);assert f.shape==(1,len(arr),768) and torch.isfinite(f).all()
        return f
    if a.phase=="dev":
        assert restore(final)==conf["steps"]
        out=a.run/f"{a.arm}-ctc-dev";out.mkdir(exist_ok=True)
        with torch.inference_mode():
            for j,r in enumerate(conf["dev"]):
                guard(a.run);fp=out/(f'{r["index"]:04d}.json')
                if fp.exists():assert json.loads(fp.read_text())["config"]==cfg;continue
                t=ref(r,True);assert refsha(t)==r["ref_sha"];f=feature(r,True);ix=head(f)[0].argmax(-1).unique_consecutive().tolist()
                pred=normalize("".join(chars[k] for k in ix if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
                write(fp,dict(index=r["index"],speaker=r["speaker"],condition=r["condition"],ref_sha=r["ref_sha"],ref_chars=len(t),edits=edit_distance(t,pred),pred=pred,config=cfg))
                if (j+1)%16==0:print("DEV",a.arm,j+1,flush=True);torch.mps.empty_cache()
        return
    order=conf["train"].copy();random.Random(conf["seed"]).shuffle(order);smoke=a.phase=="smoke"
    if smoke:order=[next(r for r in order if r["condition"]=="real"),next(r for r in order if r["condition"]=="still")]
    if not smoke and final.exists():assert restore(final)==conf["steps"];return
    start=restore(latest,True) if not smoke and latest.exists() else 0
    for j in range(start,len(order)):
        guard(a.run);r=order[j];t=ref(r,False);assert refsha(t)==r["ref_sha"];torch.manual_seed(520027+j);opt.zero_grad(set_to_none=True)
        f=feature(r,False);lp=head(f).float().log_softmax(-1);target=[charid.get(c,charid["<unk>"]) for c in t]
        loss=F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(target),torch.tensor([lp.shape[1]]),torch.tensor([len(target)]),blank=0,zero_infinity=False).to(device) if target else -.5*lp[0,:,0].mean()
        assert torch.isfinite(loss);loss.backward();assert all(p.grad is None for p in enc.parameters() if not p.requires_grad)
        norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm) and float(norm)>0
        if smoke:
            checks=[]
            for g in opt.param_groups:
                q=next(q for q in g["params"] if q.grad is not None and float(q.grad.norm())>0);checks.append((q,q.detach().clone()))
        opt.step()
        if smoke:assert all(not torch.equal(q,b) for q,b in checks)
        if smoke or (j+1)%16==0:print("TRAIN",a.arm,j+1,len(order),float(loss.detach()),float(norm),flush=True);torch.mps.empty_cache()
        if not smoke and ((j+1)%32==0 or j+1==len(order)):save(latest,j+1,True)
    if not smoke:save(final,len(order))
    print("SMOKE PASS" if smoke else "TRAIN COMPLETE",a.arm,flush=True)
if __name__=="__main__":main()
