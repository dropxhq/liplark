"""Controlled greyscale crop diagnostic using exactly the historical enhanced CNVSRC."""
import argparse,hashlib,json,os,pathlib,sys,time
from training.evaluation.cer import normalize,edit_distance
from training.datasets.select_raw_face_train_ranges import guard

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    guard(a.run,True)
    import torch,numpy as np,yaml
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available()
    device=torch.device("mps")
    data,run=a.data,a.run;root=data/"qwen-asr-vision"
    provenance=json.loads((root/"ctc-prefix-fusion-20261224/manifest.json").read_text())["provenance"]
    base=data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt"
    assert sha(base)==provenance["native_checkpoint_sha"] and sha(delta)==provenance["enhanced_checkpoint_sha"]
    source=data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(source));sys.path.append(str(data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(x.split()[0] for x in (source/"datamodule/char_units.txt").read_text().splitlines() if x.strip()),"<eos>"]
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((source/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(base,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088
    vp=dict(model.encoder.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(tuple(f"encoders.{i}." for i in range(len(model.encoder.encoders)-2,len(model.encoder.encoders))))}
    with torch.no_grad():
        for k,v in ck["vision"].items():vp[k].copy_(v)
    del ck,vp
    enc=model.encoder.eval().requires_grad_(False).to(device);head=model.ctc.ctc_lo.eval().requires_grad_(False).to(device);del model
    fixed=run.parent/"vlm-paired-probe-20261225/manifest.json"
    state=json.loads((run/"summary.json").read_text());verified=json.loads((run/"verified-summary.json").read_text())
    assert verified["state"]=="verified" and state["manifest_sha256"]==verified["manifest_sha256"]==sha(fixed)
    rows=[x for x in json.loads(fixed.read_text()) if not x["negative"]];recs={x["id"]:x for x in state["samples"]}
    assert len(rows)==len(recs)==11 and {x["id"] for x in rows}==set(recs)
    results=run/"ctc-results";results.mkdir(exist_ok=True)
    config=dict(native_sha=provenance["native_checkpoint_sha"],enhanced_sha=provenance["enhanced_checkpoint_sha"],manifest_sha=sha(fixed))
    with torch.inference_mode():
        for i,r in enumerate(rows):
            ident=r["id"];rec=recs[ident];p=run/(ident+".npz");assert sha(p)==rec["npz_sha256"]
            with np.load(p,allow_pickle=False) as z:
                raw=z["raw"];official=z["official"];mask=z["raw_valid"]
            n=len(raw);ref=normalize(r["reference"]);assert len(official)>=n
            arms={"official_full":official,"official_overlap":official[:n],"recrop_overlap":raw}
            if i<3:
                assert mask[0]
                arms.update(official_static=np.repeat(official[:1],75,axis=0),recrop_static=np.repeat(raw[:1],75,axis=0))
            for arm,frames in arms.items():
                guard(run); dst=results/(ident+"-"+arm+".json")
                if dst.exists():
                    assert json.loads(dst.read_text())["config"]==config;continue
                target="" if arm.endswith("_static") else ref
                x=torch.from_numpy(frames.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
                t=time.monotonic();f,_=enc(x,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all()
                idx=head(f)[0].argmax(-1).unique_consecutive().tolist()
                pred=normalize("".join(chars[k] for k in idx if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
                torch.mps.synchronize();o=dict(id=ident,arm=arm,frames=len(frames),missing=rec["raw_missing"] if arm=="recrop_overlap" else 0,ref_n=len(target),ref_sha=hashlib.sha256(target.encode()).hexdigest(),pred=pred,edits=edit_distance(target,pred),seconds=time.monotonic()-t,config=config)
                tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(o,ensure_ascii=False));tmp.replace(dst)
                print(ident,arm,o["edits"],o["ref_n"],round(o["seconds"],3),flush=True)
                del x,f;torch.mps.empty_cache()
    print("COMPLETE",flush=True)
if __name__=="__main__":main()
