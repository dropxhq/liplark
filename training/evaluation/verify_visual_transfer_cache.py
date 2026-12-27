"""Independent cache verification before Exp61 Qwen training."""
import argparse,csv,json,hashlib,pathlib,zipfile,os,math
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();d,r=a.data,a.run;guard(r,True);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 import torch
 torch.set_num_threads(2);q=d/"qwen-asr-vision";src=d/"raw-face-20261225";old=src/"bridge-multiepoch-20261226";rec=src/"crop-parity-fixed647-20261225";deep=q/"visual-deep-scale-20261226";anchor=q/"ctc-prefix-fusion-20261224/manifest.json"
 train=old/"train-manifest.json";spec=load(train);m=load(anchor);fit=load(r/"fit-feature-manifest.json");dev=load(r/"dev-feature-manifest.json");visual=deep/"B-train-final.pt"
 conf=fit["config"];assert conf==dev["config"] and conf["train_manifest_sha"]==sha(train) and conf["anchor_sha"]==sha(anchor) and conf["checkpoint_sha"]==sha(visual) and conf["recrop_manifest_sha"]==sha(rec/"recrop-feature-manifest.json")
 assert len(fit["rows"])==6168 and len(dev["rows"])==647 and dev["paired_ctc_matches"]==553
 # Confirm previous B is actually the matched control (not a different data budget).
 prev=torch.load(old/"B-final.pt",map_location="cpu",weights_only=True);c=prev["config"];assert prev["n"]==12672 and c["nreal"]==6144 and c["epochs"]==2 and c["static_repeats"]==8 and c["seed"]==590126 and c["train_manifest_sha"]==sha(train) and c["lr"]==2e-5 and c["kd"]==.3 and c["temperature"]==2 and c["bridge_sha"]==spec["warm_sha"] and c["confidence"]=="uniform" and c["width"]==4 and c["beta"]==.3 and c["k"]==16 and c["max_decode"]==96
 assert load(old/"full-verified-summary.json")["state"]=="verified";del prev
 refs={v["index"]:v for v in load(rec/"recrop-feature-manifest.json")["rows"]};frames=0;audit=0;placeholders=[]
 def check(folder,x,row):
  nonlocal frames
  assert x["index"]==row["index"] and x["id"]==row["id"] and x["condition"]==row["condition"] and x["config"]==conf
  pp=folder/f'{x["index"]:04d}.pt';assert sha(pp)==x["feature_sha"] and load(pp.with_suffix(".json"))==x
  t=torch.load(pp,weights_only=True,map_location="cpu");assert t["index"]==x["index"] and t["config"]==conf and t["source_sha"]==x["source_sha"] and t["f"].shape==(1,x["frames"],768) and t["f"].dtype==torch.float32 and torch.isfinite(t["f"]).all()
  frames+=x["frames"]
 with zipfile.ZipFile(d/"processed_train.zip") as z:
  for j,(x,y) in enumerate(zip(fit["rows"],spec["rows"])):
   if j%128==0:guard(r);print("FIT VERIFIED",j,flush=True)
   row=y["row"];check(r/"fit-features",x,row);assert x["frames"]==y["frames"] and not x["placeholder"]
   assert x["source_sha"]==hashlib.sha256(z.read("processed_train/"+row["id"].removesuffix("-still")+".mp4")).hexdigest()
 for j,(x,row) in enumerate(zip(dev["rows"],m["rows"])):
  if j%128==0:guard(r);print("DEV VERIFIED",j,flush=True)
  check(r/"dev-features",x,row);rr=refs[x["index"]];assert x["frames"]==rr["frames"]
  if x["placeholder"]:
   assert row["condition"]=="still" and row["id"] in ("still_01","still_02","still_03");assert x["source_sha"]==rr["feature_sha"];placeholders.append(x["index"])
  else:assert x["source_sha"]==rr["source_sha"]
  p=deep/"B-ctc-dev"/f'official-{x["index"]:04d}.json'
  if p.exists():assert x["ctc_pred"]==load(p)["pred"];audit+=1
 assert audit==553 and len(placeholders)==3,(audit,placeholders)
 out=dict(state="verified",fit_sha=sha(r/"fit-feature-manifest.json"),dev_sha=sha(r/"dev-feature-manifest.json"),train_sha=sha(train),visual_sha=sha(visual),control_sha=sha(old/"B-final.pt"),fit_rows=6168,dev_rows=647,frames=frames,ctc_matches=audit,placeholders=placeholders);p=r/"cache-verified.json";p.write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=="__main__":main()
