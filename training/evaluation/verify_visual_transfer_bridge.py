"""Independently verify Exp61 trained and no-transfer diagnostic vs matched Exp59B."""
import argparse,collections,hashlib,json,os,pathlib,statistics
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.ctc_guided_temporal_warp import choose
def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args();r=a.run;guard(r,True);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 assert load(r/"bridge-status.json")["state"]=="complete"
 src=r.parent/"crop-parity-fixed647-20261225";matched=r.parent/"bridge-multiepoch-20261226";old=r.parent/"scale-bridge-replay-20261226"
 mf=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(mf)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
 m=load(mf);pilot=choose(m["rows"]);rows={x["index"]:x for x in m["rows"] if a.full or x["index"] in pilot}
 fm=r/"dev-feature-manifest.json";fr={x["index"]:x for x in load(fm)["rows"]};cache=load(r/"cache-verified.json");assert cache["state"]=="verified" and cache["dev_sha"]==sha(fm) and cache["control_sha"]==sha(matched/"B-final.pt")
 assert load(matched/"full-verified-summary.json")["state"]=="verified" and load(old/"full-verified-summary.json")["state"]=="verified"
 import torch
 torch.set_num_threads(2);ck=r/"B-final.pt";csha=sha(ck);d=torch.load(ck,map_location="cpu",weights_only=True);last=torch.load(r/"B-latest.pt",map_location="cpu",weights_only=True);control=torch.load(matched/"B-final.pt",map_location="cpu",weights_only=True)
 cfg=d["config"];assert cfg==last["config"] and d["n"]==last["n"]==12672
 assert cfg["visual_sha"]==cache["visual_sha"] and cfg["fit_sha"]==cache["fit_sha"] and cfg["feature_manifest_sha"]==cache["dev_sha"] and cfg["train_manifest_sha"]==cache["train_sha"]
 assert cfg["pilot"]==pilot and all(cfg[k]==v for k,v in control["config"].items() if k!="feature_manifest_sha")
 assert sum(v.numel() for v in d["bridge"].values())==3285888
 h=hashlib.sha256()
 for k,v in d["bridge"].items():
  assert torch.isfinite(v).all() and torch.equal(v,last["bridge"][k]);h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
 assert h.hexdigest()==d["bridge_weight_sha"]==last["bridge_weight_sha"];assert {int(v["step"]) for v in last["opt"]["state"].values()}=={12672}
 del d,last,control
 files={int(f.stem):f for f in (r/"B-dev").glob("*.json")};assert set(files)==set(rows)
 vals=collections.defaultdict(dict)
 for i,f in files.items():
  o=load(f);row=rows[i];bp=src/"qwen-recrop-results"/f"{i:04d}.json";base=load(bp)
  assert o["config"]==cfg and o["checkpoint_sha"]==csha and o["id"]==row["id"] and o["condition"]==row["condition"] and o["ref_n"]==len(row["ref"]) and o["baseline_sha"]==sha(bp) and o["feature_sha"]==fr[i]["feature_sha"]
  assert base["ref_sha"]==hashlib.sha256(row["ref"].encode()).hexdigest()
  x=load(matched/"B-dev"/f"{i:04d}.json");assert x["checkpoint_sha"]==cache["control_sha"] and x["id"]==row["id"] and x["baseline_sha"]==sha(bp)
  e=load(old/"results"/f"{i:04d}.json");assert e["id"]==row["id"] and e["baseline_sha"]==sha(bp)
  for name,v in [("historical",base["output"]),("expanded",e["output"]),("matched",x["output"]),("untrained_new",o["control"]),("trained_new",o["output"])]:
   assert v["edits"]==edit_distance(row["ref"],v["pred"]);vals[name][i]=v
 scores={}
 for label,v in vals.items():
  agg=collections.defaultdict(lambda:[0,0]);groups={}
  for k in ("real","shuffled","still"):
   ids=[i for i,x in rows.items() if x["condition"]==k];char=sum(len(rows[i]["ref"]) for i in ids);ed=sum(v[i]["edits"] for i in ids)
   groups[k]=dict(n=len(ids),edits=ed,chars=char,cer=100*ed/char if char else None,unfinished=sum(not v[i]["finished"] for i in ids),nonempty=sum(bool(v[i]["pred"]) for i in ids),median_s=statistics.median(v[i]["seconds"] for i in ids))
   if k=="real":
    for i in ids:
     s=rows[i]["id"].split("_")[0];agg[s][0]+=v[i]["edits"];agg[s][1]+=len(rows[i]["ref"])
  assert len(agg)==11 and groups["real"]["chars"]==(19730 if a.full else 1262)
  scores[label]=dict(groups=groups,speakers=dict(agg))
 assert scores["historical"]["groups"]["real"]["edits"]==(10575 if a.full else 654) and scores["expanded"]["groups"]["real"]["edits"]==(10010 if a.full else 609) and scores["matched"]["groups"]["real"]["edits"]==(9904 if a.full else 580)
 def gain(left,right):
  x,y=scores[left],scores[right];sp=sorted(x["speakers"]);d=np.array([x["speakers"][s][0]-y["speakers"][s][0] for s in sp]);n=np.array([x["speakers"][s][1] for s in sp]);idx=np.random.default_rng(610127).integers(0,len(sp),(10000,len(sp)));ds=[vals[left][i]["edits"]-vals[right][i]["edits"] for i,q in rows.items() if q["condition"]=="real"]
  return dict(pp=float(100*d.sum()/n.sum()),ci=np.quantile(100*d[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist(),improved=sum(z>0 for z in ds),worse=sum(z<0 for z in ds),same=sum(z==0 for z in ds),speakers_improved=int((d>0).sum()))
 cmp={k:gain(k,"trained_new") for k in ("historical","expanded","matched","untrained_new")}
 g=scores["trained_new"]["groups"];candidate=cmp["historical"]["pp"]>=2 and cmp["expanded"]["pp"]>=0 and g["real"]["unfinished"]==0 and g["still"]["nonempty"]==0
 out=dict(state="verified",full=a.full,checkpoint_sha=csha,config=cfg,scores=scores,comparisons=cmp,candidate=candidate)
 (r/("full-verified-summary.json" if a.full else "verified-summary.json")).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
