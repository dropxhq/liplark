"""Frozen historical CNVSRC features for Exp39, without a second large CTC cache."""
import argparse,hashlib,json,os,pathlib,sys,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def atomic(p, obj):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    run,data=a.run,a.data;guard(run,True)
    import torch,numpy as np,yaml
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();dev=torch.device("mps")
    root=data/"qwen-asr-vision";mf=root/"ctc-prefix-fusion-20261224/manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());provenance=m["provenance"];base=data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt"
    assert sha(base)==provenance["native_checkpoint_sha"] and sha(delta)==provenance["enhanced_checkpoint_sha"]
    pm=run/"pair-manifest.json";summary=json.loads((run/"summary.json").read_text());ver=json.loads((run/"verified-summary.json").read_text());assert ver["state"]=="verified" and ver["manifest_sha256"]==summary["manifest_sha256"]==sha(pm) and len(summary["samples"])==495
    recs={x["id"]:x for x in summary["samples"]};assert len(recs)==495
    source=data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(source));sys.path.append(str(data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=m["chars"];model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((source/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(base,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    vp=dict(model.encoder.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(model.encoder.encoders)-2,len(model.encoder.encoders))))}
    with torch.no_grad():
        for k,v in ck["vision"].items():vp[k].copy_(v)
    del ck,vp
    enc=model.encoder.eval().requires_grad_(False).to(dev);weight=model.ctc.ctc_lo.weight.detach().cpu().float();bias=model.ctc.ctc_lo.bias.detach().cpu().float();del model
    origins=root/"warm2a-logit-kd-20261223/enhanced_features"
    def augment(frames,condition):
        if condition=="still":return np.repeat(frames[:1],75,axis=0)
        if condition=="shuffled":return frames[np.random.default_rng(20261222).permutation(len(frames))]
        return frames
    def encode(frames):
        x=torch.from_numpy(frames.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(dev)
        f,_=enc(x,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all();torch.mps.synchronize()
        return f.cpu()
    def ctc_pred(f):
        ids=torch.nn.functional.linear(f.float(),weight,bias)[0].argmax(-1).unique_consecutive().tolist()
        return normalize("".join(chars[k] for k in ids if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
    def control(r):
        p=origins/f'{r["index"]:04d}.pt';assert sha(p)==r["feature_sha"]
        return torch.load(p,map_location="cpu",weights_only=True)
    conf=dict(source_manifest_sha=mh,pair_manifest_sha=sha(pm),native_sha=provenance["native_checkpoint_sha"],enhanced_sha=provenance["enhanced_checkpoint_sha"],permutation_seed=20261222)
    out=run/"recrop-features";out.mkdir(exist_ok=True)
    with torch.inference_mode():
        audit=[]
        for r in m["rows"]:
            if r["index"] not in m["smoke"]:continue
            guard(run);old=control(r);i=r["id"].removesuffix("-still")
            if i in recs:
                with np.load(run/(i+".npz"),allow_pickle=False) as z:f=encode(augment(z["official"],r["condition"]))
            else:f=old["f"]
            error=float((f-old["f"]).abs().max());same=ctc_pred(f)==r["ctc_pred"]
            assert f.shape==old["f"].shape and torch.allclose(f,old["f"],atol=3e-4,rtol=1e-4) and same,(r["index"],error,same)
            audit.append(dict(index=r["index"],max_abs_error=error,ctc_matches=same))
        assert len(audit)==15
        atomic(run/"official-feature-smoke.json",dict(config=conf,audit=audit));print("OFFICIAL SMOKE",len(audit),max(x["max_abs_error"] for x in audit),flush=True)
        records=[]
        for j,r in enumerate(m["rows"]):
            guard(run);i=r["id"].removesuffix("-still");dst=out/f'{r["index"]:04d}.pt';meta=out/f'{r["index"]:04d}.json'
            if i in recs:
                npz=run/(i+".npz");source_sha=recs[i]["npz_sha256"];assert sha(npz)==source_sha
            else:
                assert r["condition"]=="still" and i in ("still_01","still_02","still_03");source_sha=r["feature_sha"]
            t=time.monotonic()
            if meta.exists():
                o=json.loads(meta.read_text());assert o["config"]==conf and o["source_sha"]==source_sha and o["feature_sha"]==sha(dst)
            else:
                if i in recs:
                    with np.load(npz,allow_pickle=False) as z:
                        arr=z["raw"];mask=z["raw_valid"];condition=r["condition"]
                        assert len(arr)==recs[i]["raw_frames"]
                        missing=int((~mask).sum()) if condition!="still" else (0 if mask[0] else 75)
                        f=encode(augment(arr,condition))
                else:
                    f=control(r)["f"];missing=0
                obj=dict(index=r["index"],f=f,frames=f.shape[1],source_sha=source_sha,config=conf)
                tmp=dst.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(dst)
                o=dict(index=r["index"],id=r["id"],tag=r["tag"],condition=r["condition"],frames=f.shape[1],missing=missing,source_sha=source_sha,feature_sha=sha(dst),ctc_pred=ctc_pred(f),seconds=time.monotonic()-t,config=conf)
                atomic(meta,o)
            records.append(o)
            if j%8==0:print("FEATURE",j+1,r["index"],flush=True);torch.mps.empty_cache()
        assert len(records)==647 and len({x["index"] for x in records})==647
        atomic(run/"recrop-feature-manifest.json",dict(config=conf,rows=records,source_manifest_sha=mh))
        print("COMPLETE",len(records),flush=True)
if __name__=="__main__":main()
