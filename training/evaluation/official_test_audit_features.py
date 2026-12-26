"""Independent official test audit features from raw FACE only."""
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
    mf=run/"audit-manifest.json";assert sha(mf)=="caabc1349d8fe019265b5a621a05d0ece6c8d2b0d912c97b7ef12751fe58770e"
    records=json.loads((run/"download-verified.json").read_text());assert records["manifest_sha"]==sha(mf) and len(records["records"])==42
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
    from training.evaluation.raw_face_crop_parity import decode
    from runtime.paths import MODELS
    import cv2
    cv2.setNumThreads(2)
    template=np.load(MODELS/"cnv/preparation/20words_mean_face.npy")[[28,33,36,39,42,45,48,54]]
    out=run/"features";out.mkdir(exist_ok=True);idx=[]
    def encode(frames):
        x=torch.from_numpy(frames.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(dev)
        f,_=enc(x,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all();return f.cpu()
    # Replay an existing known feature to prove identical visual preprocessing/encoder path.
    oldrun=data/"raw-face-20261225/crop-parity-fixed647-20261225"; oldrows=json.loads((oldrun/"recrop-feature-manifest.json").read_text())["rows"]
    one=next(x for x in m["rows"] if x["condition"]=="real" and x["index"] in m["smoke"])
    oldrec=next(x for x in oldrows if x["index"]==one["index"])
    with torch.inference_mode():
        with np.load(oldrun/(one["id"]+".npz"),allow_pickle=False) as z:f=encode(z["raw"])
        oldpth=oldrun/"recrop-features"/f'{one["index"]:04d}.pt';assert sha(oldpth)==oldrec["feature_sha"]
        ref=torch.load(oldpth,map_location="cpu",weights_only=True)["f"];assert torch.allclose(f,ref,atol=3e-4,rtol=1e-4)
        print("ENCODER CONTROL",one["index"],float((f-ref).abs().max()),flush=True)
        for row in records["records"]:
            guard(run);ident=row["id"];path=run/"face-clips"/(ident+".mp4");assert sha(path)==row["sha256"]
            dst=out/(ident+".pt");meta=out/(ident+".json")
            if meta.exists():
                o=json.loads(meta.read_text());assert o["feature_sha"]==sha(dst) and o["video_sha"]==sha(path)
            else:
                raw=decode(path,True,template,run);f=encode(raw["frames"])
                tmp=dst.with_suffix(".tmp");torch.save(dict(f=f,id=ident),tmp);tmp.replace(dst)
                o=dict(id=ident,frames=len(raw["frames"]),missing=int((~raw["valid"]).sum()),feature_sha=sha(dst),video_sha=sha(path));atomic(meta,o)
            idx.append(o);print("ENCODE",len(idx),ident,o["frames"],o["missing"],flush=True);torch.mps.empty_cache()
    atomic(run/"feature-manifest.json",dict(manifest_sha=sha(mf),native_sha=provenance["native_checkpoint_sha"],enhanced_sha=provenance["enhanced_checkpoint_sha"],rows=idx))
    print("COMPLETE",flush=True)
if __name__=="__main__":main()
