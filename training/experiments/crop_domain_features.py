"""Exp44: matched official crop frozen visual cache, same 133 fit-only rows."""
import argparse,csv,hashlib,json,os,pathlib,random,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize
from training.evaluation.ctc_prefix_experiment import sha

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";a.run.mkdir(exist_ok=True,parents=True);guard(a.run,True)
    import torch,numpy as np,yaml
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";source=a.data/"raw-face-20261225/fit-motion-20261225";v=json.loads((source/"verified-summary.json").read_text());s=json.loads((source/"summary.json").read_text())
    assert v["state"]=="verified" and v["summary_sha"]==sha(source/"summary.json")=="1b359f0e4ead297d21fba847434ab6863ece398488c5119829a92eed9dfa4cb7" and len(s["samples"])==117 and v["motion_coverage"]==1
    ref=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(ref)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";m=json.loads(ref.read_text());pr=m["provenance"]
    native=a.data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";assert sha(native)==pr["native_checkpoint_sha"] and sha(delta)==pr["enhanced_checkpoint_sha"]
    samples=s["samples"];speakers=sorted({x["speaker"] for x in samples});random.Random(402025).shuffle(speakers);dev=set(speakers[:4]);fit=set(speakers[4:]);assert len(dev)==4 and len(fit)==12
    ids={x["id"]:x for x in samples};meta=a.data/"meta_train.csv"
    with meta.open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:x["TEXT"] for x in csv.DictReader(f) if x["ID"] in ids}
    assert set(texts)==set(ids) and all(hashlib.sha256(texts[i].encode()).hexdigest()==x["text_sha"] for i,x in ids.items())
    rows=[];first={}
    for x in samples:
        first.setdefault(x["speaker"],x["id"]);t=normalize(texts[x["id"]]);assert t
        rows.append(dict(id=x["id"],speaker=x["speaker"],split="dev" if x["speaker"] in dev else "fit",condition="real",npz_sha=x["npz_sha256"],ref_sha=hashlib.sha256(t.encode()).hexdigest(),chars=len(t)))
    for sp,i in sorted(first.items()):
        rows.append(dict(id=i,speaker=sp,split="dev" if sp in dev else "fit",condition="still",npz_sha=ids[i]["npz_sha256"],ref_sha=hashlib.sha256(b"").hexdigest(),chars=0))
    config=dict(source_summary_sha=v["summary_sha"],native_sha=pr["native_checkpoint_sha"],enhanced_sha=pr["enhanced_checkpoint_sha"],historical_manifest=sha(ref),meta_sha=sha(meta),seed=402025,split=dict(fit=sorted(fit),component_dev=sorted(dev)),rows=rows)
    mf=a.run/"manifest.json";encoded=json.dumps(config,sort_keys=True)
    if mf.exists():assert mf.read_text()==encoded
    else:mf.write_text(encoded)
    assert sha(mf)=="c62ee4ff916187cd516645b8d685564021551bdd2a8c3f1aa09dca978d55e76e"
    print("SPLIT",len(fit),len(dev),[(k,sum(x["split"]==k and x["condition"]=="real" for x in rows)) for k in ("fit","dev")],flush=True)
    src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    model=E2E(len(m["chars"]),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    vp=dict(model.encoder.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(model.encoder.encoders)-2,len(model.encoder.encoders))))}
    with torch.no_grad():
        for k,val in ck["vision"].items():vp[k].copy_(val)
    del ck,vp;enc=model.encoder.eval().requires_grad_(False).to(device);del model
    out=a.run/"official-features";out.mkdir(exist_ok=True);mh=sha(mf);records=[]
    with torch.inference_mode():
        for j,r in enumerate(rows):
            guard(a.run);stem=f"{j:03d}";dst=out/(stem+".pt");path=source/(r["id"]+".npz");assert sha(path)==r["npz_sha"]
            if dst.exists():
                o=torch.load(dst,map_location="cpu",weights_only=True);assert o["manifest_sha"]==mh and o["row"]==r
            else:
                with np.load(path,allow_pickle=False) as z:
                    frames=z["official"];assert frames.ndim==3 and frames.shape[1:]==(88,88);motion=np.zeros((len(frames),64),np.float32)
                if r["condition"]=="still":frames=np.repeat(frames[:1],75,axis=0);motion=np.zeros((75,64),np.float32)
                x=torch.from_numpy(frames.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device);f,_=enc(x,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all()
                o=dict(manifest_sha=mh,row=r,f=f.cpu(),motion=torch.from_numpy(motion.copy())[None]);tmp=dst.with_suffix(".tmp");torch.save(o,tmp);tmp.replace(dst)
            assert o["motion"].shape==(1,o["f"].shape[1],64) and torch.isfinite(o["motion"]).all() and torch.isfinite(o["f"]).all()
            records.append(dict(index=j,row=r,sha=sha(dst),frames=o["f"].shape[1]));del o
            if j%8==0:print("CACHE",j+1,len(rows),flush=True);torch.mps.empty_cache()
    assert len(records)==133;tmp=a.run/"official-index.tmp";tmp.write_text(json.dumps(dict(manifest_sha=mh,records=records),sort_keys=True));tmp.replace(a.run/"official-index.json");print("COMPLETE",len(records),flush=True)
if __name__=="__main__":main()
