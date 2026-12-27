"""Exp60: matched specialist visual depth with real streamed crops. Isolated smoke checkpoints."""
from training.storage import save_checkpoint
import argparse,csv,hashlib,json,os,pathlib,random,sys,tempfile,time,zipfile,statistics
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha
EXPECTED="e8924d734951aff80b7cd55cc13e57d9792ab630a34ec21fee79cb3ff0855b6e"
def write(p,o):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True));t.replace(p)
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True)
    p.add_argument("--arm",choices=["A","B"],required=True);p.add_argument("--phase",choices=["smoke","train","dev"],required=True)
    p.add_argument("--stop-after",type=int);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch,cv2,numpy as np,yaml
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    assert torch.backends.mps.is_available();dev=torch.device("mps")
    d,r=a.data,a.run;root=d/"qwen-asr-vision";mf=r/"fit-manifest.json"
    assert sha(mf)==EXPECTED and json.loads((r/"preflight-verified.json").read_text())["manifest_sha"]==EXPECTED
    m=json.loads(mf.read_text());rows=m["rows"];static=m["static"];assert len(rows)==20480 and len(static)==32
    inv=json.loads((r/"candidate-inventory.json").read_text());assert sha(r/"candidate-inventory.json")==m["inventory_sha"]
    splitf=root/"speaker-invariant-20261225/manifest.json";assert sha(splitf)==inv["split_sha"]
    split=json.loads(splitf.read_text())["split_speakers"];fit=set(split["fit"]);assert len(fit)==145 and {x["speaker"] for x in rows}==fit
    assert not {x["id"] for x in rows}&set(inv["excluded_ids"]) and not fit&set(split["dev"]) and not fit&set(split["locked"])
    old=root/"visual-long-scale-20261226/manifest.json";assert sha(old)==inv["previous_manifest_sha"];prev=json.loads(old.read_text());assert static==prev["still"]
    zpath=d/"processed_train.zip";met=d/"meta_train.csv";assert (zpath.stat().st_size,zpath.stat().st_mtime_ns)==(inv["zip_size"],inv["zip_mtime_ns"]) and sha(met)==inv["metadata_sha"]
    with met.open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f)}
    anchor=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(anchor)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    am=json.loads(anchor.read_text());native=d/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt"
    assert sha(native)==am["provenance"]["native_checkpoint_sha"] and sha(delta)==am["provenance"]["enhanced_checkpoint_sha"]
    source=d/"cnvsrc2025-source/VSR";sys.path.insert(0,str(source));sys.path.append(str(d/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (source/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"];assert chars==am["chars"];charid={c:i for i,c in enumerate(chars)}
    torch.manual_seed(600026)
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((source/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    enc=model.encoder;head=model.ctc.ctc_lo;vp=dict(enc.named_parameters())
    assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(enc.encoders)-2,len(enc.encoders))))}
    with torch.no_grad():
        for k,x in ck["vision"].items():vp[k].copy_(x)
    del ck,vp,model
    enc.eval().requires_grad_(False).to(dev);head.eval().requires_grad_(True).to(dev)
    depth=1 if a.arm=="A" else 4;blocks=nn.ModuleList(list(enc.encoders)[-depth:]);blocks.requires_grad_(True)
    num=sum(x.numel() for x in enc.parameters() if x.requires_grad);assert num==14204160*depth
    opt=torch.optim.AdamW([dict(params=head.parameters(),lr=2e-5),dict(params=blocks.parameters(),lr=5e-6)],weight_decay=.01,foreach=False)
    params=[x for g in opt.param_groups for x in g["params"]]
    def item(q,c):return dict(q,condition=c)
    real=[item(x,"real") for x in rows];still=[item(x,"still") for x in static]
    phase="smoke" if a.phase=="smoke" else "train"
    # Equal examples and schedule across arms. 96 real duration quantiles incl longest, 4 stills; no smoke weights enter train.
    if phase=="smoke":
        sr=sorted(real,key=lambda x:(x["frames"],x["id"]));order=[sr[round(j*(len(sr)-1)/95)] for j in range(96)]+still[:4]
        random.Random(600027).shuffle(order);assert len({q["id"] for q in order})==100
    else:
        order=[]
        for epoch in range(2):
            ep=real.copy()+still*8;random.Random(600027+epoch).shuffle(ep);order.extend(ep)
        assert len(order)==41472
    cfg=dict(manifest=EXPECTED,anchor_sha=sha(anchor),native_sha=am["provenance"]["native_checkpoint_sha"],enhanced_sha=am["provenance"]["enhanced_checkpoint_sha"],arm=a.arm,depth=depth,phase=phase,steps=len(order),seed=600026,head_lr=2e-5,vision_lr=5e-6,static_loss=.5,clip=1.,weight_decay=.01,order_sha=digest(json.dumps([(q["id"],q["condition"]) for q in order])),trainable_vision=num,trainable_head=sum(x.numel() for x in head.parameters()),input="stream_96_center88",epochs=2 if phase=="train" else None)
    latest=r/f"{a.arm}-{phase}-latest.pt";final=r/f"{a.arm}-{phase}-final.pt";metrics=r/f"{a.arm}-{phase}-metrics.json"
    def snapshot(mod):return {k:v.detach().cpu() for k,v in mod.state_dict().items()}
    def save(path,n,optimizer=False):
        o=dict(config=cfg,n=n,head=snapshot(head),blocks=snapshot(blocks))
        if optimizer:o["opt"]=opt.state_dict()
        save_checkpoint(o,path)
    def restore(path,optimizer=False):
        s=torch.load(path,weights_only=True,map_location="cpu");assert s["config"]==cfg
        head.load_state_dict(s["head"],strict=True);blocks.load_state_dict(s["blocks"],strict=True)
        if optimizer:
            opt.load_state_dict(s["opt"]);counts=[float(v["step"]) for v in opt.state.values() if "step" in v];assert counts and min(counts)==max(counts)==s["n"]
        return s["n"]
    def pixel(q,z,path):
        member=f"processed_train/{q['id']}.mp4";raw=z.read(member)
        if "video_sha" in q:assert hashlib.sha256(raw).hexdigest()==q["video_sha"] and z.getinfo(member).CRC==q["crc"]
        path.write_bytes(raw);cap=cv2.VideoCapture(str(path));frames=[]
        try:
            assert 24.5<=cap.get(cv2.CAP_PROP_FPS)<=25.5
            while True:
                ok,bgr=cap.read()
                if not ok:break
                g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);assert g.shape==(96,96);frames.append(g[4:92,4:92].copy())
                if q["condition"]=="still":break
        finally:cap.release()
        assert frames
        if q["condition"]=="still":frames=frames*75
        elif "frames" in q:assert len(frames)==q["frames"]
        return np.stack(frames)
    def feature(arr):
        x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(dev)
        f,_=enc(x,None);assert f.shape==(1,len(arr),768) and torch.isfinite(f).all();return f
    def predict(arr):
        f=feature(arr);ix=head(f)[0].argmax(-1).unique_consecutive().tolist()
        return normalize("".join(chars[k] for k in ix if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
    if a.phase=="dev":
        assert restore(final)==len(order)
        # Internal component dev plus exact Exp39 official recrop real and genuine still.
        devout=r/f"{a.arm}-ctc-dev";devout.mkdir(exist_ok=True)
        with zipfile.ZipFile(zpath) as z,tempfile.TemporaryDirectory(dir=r) as tmp,torch.inference_mode():
            path=pathlib.Path(tmp)/"v.mp4"
            for j,q in enumerate([item(q,"real") for q in prev["dev"]]+[item(q,"still") for q in prev["devstill"]]):
                guard(r);name="internal-"+q["condition"]+"-"+q["id"]+".json";dst=devout/name
                if dst.exists():assert json.loads(dst.read_text())["config"]==cfg;continue
                assert q["speaker"] in set(split["dev"]);t=texts[q["id"]];assert digest(t)==q["text_sha"];t=t if q["condition"]=="real" else ""
                pred=predict(pixel(q,z,path));write(dst,dict(config=cfg,domain="internal",id=q["id"],condition=q["condition"],speaker=q["speaker"],ref_chars=len(t),ref_sha=digest(t),pred=pred,edits=edit_distance(t,pred)))
                if (j+1)%16==0:print("DEV",a.arm,"internal",j+1,flush=True);torch.mps.empty_cache()
            rc=d/"raw-face-20261225/crop-parity-fixed647-20261225";fm=rc/"recrop-feature-manifest.json";assert sha(fm)=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
            actual=[]
            for q in am["rows"]:
                if q["condition"] not in ("real","still"):continue
                frq=fr[q["index"]];source=rc/(q["id"].removesuffix("-still")+".npz")
                if q["condition"]=="still" and (not source.exists() or not frq.get("source_sha") or frq.get("missing",0)):continue
                assert sha(source)==frq["source_sha"] and q["id"].split("_")[0] not in fit
                guard(r)
                with np.load(source,allow_pickle=False) as zz:
                    if q["condition"]=="still" and not bool(zz["raw_valid"][0]):continue
                    arr=zz["raw"];arr=np.repeat(arr[:1],75,axis=0) if q["condition"]=="still" else arr
                assert arr.shape==(frq["frames"],88,88)
                dst=devout/f'official-{q["index"]:04d}.json';actual.append(q["condition"])
                if dst.exists():assert json.loads(dst.read_text())["config"]==cfg;continue
                pred=predict(arr);t=q["ref"];write(dst,dict(config=cfg,domain="official_dev",index=q["index"],id=q["id"],speaker=q["id"].split("_")[0],condition=q["condition"],ref_chars=len(t),ref_sha=digest(t),pred=pred,edits=edit_distance(t,pred)))
                if len(actual)%16==0:print("DEV",a.arm,"official",len(actual),flush=True);torch.mps.empty_cache()
            assert actual.count("real")==495 and actual.count("still")==58
        return
    if final.exists():assert restore(final)==len(order);return
    start=restore(latest,True) if latest.exists() else 0
    telemetry=json.loads(metrics.read_text()) if metrics.exists() else dict(config=cfg,observations=[],resumes=[])
    assert telemetry["config"]==cfg
    telemetry["observations"]=[x for x in telemetry["observations"] if x["step"]<=start]
    if start:telemetry["resumes"].append(start)
    stop=min(len(order),a.stop_after or len(order));assert start<=stop
    with zipfile.ZipFile(zpath) as z,tempfile.TemporaryDirectory(dir=r) as tmp:
        path=pathlib.Path(tmp)/"v.mp4"
        for j in range(start,stop):
            guard(r);q=order[j];t=texts[q["id"]];assert digest(t)==q["text_sha"];t=t if q["condition"]=="real" else ""
            torch.manual_seed(600028+j);opt.zero_grad(set_to_none=True);tt=time.monotonic()
            f=feature(pixel(q,z,path));lp=head(f).float().log_softmax(-1);target=[charid.get(c,charid["<unk>"]) for c in t]
            assert not target or lp.shape[1]>=len(target)+sum(x==y for x,y in zip(target,target[1:]))
            loss=F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(target,dtype=torch.long),torch.tensor([lp.shape[1]]),torch.tensor([len(target)]),blank=0,zero_infinity=False).to(dev) if target else -.5*lp[0,:,0].mean()
            assert torch.isfinite(loss);loss.backward();assert all(x.grad is None for x in enc.parameters() if not x.requires_grad)
            norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm) and float(norm)>0
            # Validate actual nonzero change to head and each trainable visual block.
            checks=[]
            if phase=="smoke" and j==start:
                for mod in [head,*blocks]:
                    v=next(v for v in mod.parameters() if v.grad is not None and float(v.grad.norm())>0);checks.append((v,v.detach().clone()))
            opt.step()
            if checks:assert all(not torch.equal(v,b) for v,b in checks)
            torch.mps.synchronize()
            sec=time.monotonic()-tt
            rr=guard(r)
            if phase=="smoke" or (j+1)%16==0 or j+1==stop:
                obs=dict(step=j+1,seconds=sec,frames=int(f.shape[1]),condition=q["condition"],loss=float(loss.detach()),grad=float(norm),mps_driver_bytes=torch.mps.driver_allocated_memory(),mps_tensor_bytes=torch.mps.current_allocated_memory(),**rr);telemetry["observations"].append(obs)
                print("STEP",a.arm,phase,obs,flush=True);torch.mps.empty_cache()
            if (j+1)%(32 if phase=="smoke" else 512)==0 or j+1==stop:
                save(latest,j+1,True);write(metrics,telemetry)
    if stop==len(order):
        save(final,stop)
        if phase=="smoke":assert len(telemetry["observations"])==100 and 50 in telemetry["resumes"]
        write(metrics,telemetry)
    print("COMPLETE",a.arm,phase,stop,flush=True)
if __name__=="__main__":main()
