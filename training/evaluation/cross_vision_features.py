"""Exp51: extract new candidate visual features on the identical Exp39 recrop time grid."""
import argparse,hashlib,json,os,pathlib,sys
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
 import torch,numpy as np,yaml
 torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();dev=torch.device("mps")
 root=a.data/"qwen-asr-vision";p0=root/"ctc-prefix-fusion-20261224/manifest.json";m=json.loads(p0.read_text());source=a.run.parent/"crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 pilot=a.run/"pilot-manifest.json";pm=json.loads(pilot.read_text());assert pm["source_sha"]==sha(p0) and pm["features_sha"]==sha(fm);ids=set(pm["real"]+pm["shuffled"]+pm["still"]);assert len(ids)==49
 base=a.data/"cnvsrc2025-multi.pth";prev=root/"visual-scale-4096-20261225/B-visual-final.pt";candidate=a.run/"candidate.json";cd=json.loads(candidate.read_text());ckpt=root/"visual-long-scale-20261226/B-visual-final.pt";assert cd["candidate_sha"]==sha(ckpt) and cd["prev_sha"]==sha(prev) and cd["pilot_sha"]==sha(pilot)
 ver=json.loads((ckpt.parent/"B-verified-summary.json").read_text());assert ver["state"]=="verified" and ver["checkpoint_sha"]==sha(ckpt)
 assert sha(base)==m["provenance"]["native_checkpoint_sha"] and sha(prev)=="f0b0ddaa4eff060b975121ad51b90867cc9f2933f9d864bfdb8332ecc4e0a734"
 src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
 from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
 chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (src/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]
 assert chars==m["chars"]
 model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
 model.load_state_dict(torch.load(base,weights_only=True,map_location="cpu"),strict=True)
 ck=torch.load(prev,weights_only=True,map_location="cpu");torch.nn.ModuleList(list(model.encoder.encoders)[-2:]).load_state_dict(ck["blocks"],strict=True);del ck
 ck=torch.load(ckpt,weights_only=True,map_location="cpu");assert ck["n"]==2080 and ck["config"]["arm"]=="B";torch.nn.ModuleList(list(model.encoder.encoders)[-1:]).load_state_dict(ck["blocks"],strict=True);model.ctc.ctc_lo.load_state_dict(ck["head"],strict=True);del ck
 enc=model.encoder.eval().requires_grad_(False).to(dev);head=model.ctc.ctc_lo.eval().requires_grad_(False).cpu();del model
 out=a.run/"features";out.mkdir(exist_ok=True)
 with torch.inference_mode():
  for row in m["rows"]:
   k=row["index"]
   if k not in ids:continue
   guard(a.run);rec=fr[k];i=row["id"].removesuffix("-still");p=source/(i+".npz");assert p.exists() and sha(p)==rec["source_sha"]
   name=f"{k:04d}";dest=out/(name+".pt");meta=out/(name+".json")
   if meta.exists():
    o=json.loads(meta.read_text());assert o["feature_sha"]==sha(dest) and o["candidate_sha"]==cd["candidate_sha"] and o["source_sha"]==rec["source_sha"];continue
   with np.load(p,allow_pickle=False) as z:arr=z["raw"]
   if row["condition"]=="still":arr=np.repeat(arr[:1],75,axis=0)
   if row["condition"]=="shuffled":arr=arr[np.random.default_rng(20261222).permutation(len(arr))]
   x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(dev)
   f,_=enc(x,None);assert f.shape==(1,rec["frames"],768) and torch.isfinite(f).all();f=f.cpu()
   lp=head(f.float())[0].double().log_softmax(-1).float();assert lp.shape==(rec["frames"],len(chars)) and torch.isfinite(lp).all()
   pred=normalize("".join(chars[t] for t in lp.argmax(-1).unique_consecutive().tolist() if 0<t<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
   tmp=dest.with_suffix(".tmp");torch.save(dict(f=f,index=k,candidate_sha=cd["candidate_sha"],source_sha=rec["source_sha"]),tmp);tmp.replace(dest)
   o=dict(index=k,id=row["id"],condition=row["condition"],frames=rec["frames"],source_sha=rec["source_sha"],candidate_sha=cd["candidate_sha"],feature_sha=sha(dest),ctc_pred=pred)
   tmp=meta.with_suffix(".tmp");tmp.write_text(json.dumps(o));tmp.replace(meta);print("FEATURE",k,flush=True);torch.mps.empty_cache()
 assert len(list(out.glob("*.json")))==49
 print("FEATURE COMPLETE",flush=True)
if __name__=="__main__":main()
