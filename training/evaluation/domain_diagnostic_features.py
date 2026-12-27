"""Exp57 matched fit-only raw feature extraction; actual Exp39 encoder/CTC, no Qwen loaded."""
import argparse,json,os,pathlib,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
from training.experiments.recrop_scale_ctc import write
MANIFEST="796f0f2e427a26dd0d93249069b21a3f2ccb685da0f4dd71e808e99114b485ce"
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch,numpy as np,yaml
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    mpath=a.run/"manifest.json";assert sha(mpath)==MANIFEST;m=json.loads(mpath.read_text());assert len(m["triples"])==55
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(ref)==m["reference_sha"];meta=json.loads(ref.read_text());pr=meta["provenance"];chars=meta["chars"]
    native=a.data/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";assert sha(native)==pr["native_checkpoint_sha"] and sha(delta)==pr["enhanced_checkpoint_sha"]
    src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
    ck=torch.load(delta,weights_only=True,map_location="cpu");assert ck["n"]==1088;enc=model.encoder;head=model.ctc.ctc_lo;vp=dict(enc.named_parameters());assert set(ck["vision"])=={k for k in vp if k.startswith(("encoders.10.","encoders.11."))}
    with torch.no_grad():
        for k,v in ck["vision"].items():vp[k].copy_(v)
    del ck,vp,model;enc.eval().requires_grad_(False).to(device);head.eval().requires_grad_(False).cpu()
    pool=a.run.parent/"scale-fit-recrops-20261226";dev=a.run.parent/"crop-parity-fixed647-20261225";out=a.run/"features";out.mkdir(exist_ok=True)
    with torch.inference_mode():
        for tr in m["triples"]:
            for arm in "AB":
                guard(a.run);r=tr[arm];stem=f'{tr["pair"]:03d}-{arm}';fp=pool/(r["id"]+".npz");assert sha(fp)==r["npz_sha"];dest=out/(stem+".pt");js=out/(stem+".json")
                if js.exists():
                    o=json.loads(js.read_text());assert o["feature_sha"]==sha(dest) and o["source_sha"]==r["npz_sha"] and o["manifest_sha"]==MANIFEST;continue
                with np.load(fp,allow_pickle=False) as z:arr=z["raw"];valid=z["raw_valid"]
                assert arr.shape==(r["frames"],88,88)
                x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device);f,_=enc(x,None);assert f.shape==(1,r["frames"],768) and torch.isfinite(f).all();f=f.cpu()
                ix=head(f.float())[0].argmax(-1).unique_consecutive().tolist();pred=normalize("".join(chars[i] for i in ix if 0<i<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
                tmp=dest.with_suffix(".tmp");torch.save(dict(f=f,source_sha=r["npz_sha"],manifest_sha=MANIFEST,id=r["id"]),tmp);tmp.replace(dest)
                write(js,dict(id=r["id"],manifest_sha=MANIFEST,source_sha=r["npz_sha"],feature_sha=sha(dest),ctc_pred=pred,frames=r["frames"],missing=int((~valid).sum())));print("FEATURE",stem,flush=True);torch.mps.empty_cache()
    assert len(list(out.glob("*.json")))==110
if __name__=="__main__":main()
