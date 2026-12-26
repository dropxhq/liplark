"""Independent paired crop-domain checkpoint and output audit."""
import argparse,collections,json,pathlib,statistics,hashlib
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose

def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 import torch
 torch.set_num_threads(2);r=a.run;d=a.data;root=d/"qwen-asr-vision";orig=d/"raw-face-20261225/crop-parity-fixed647-20261225";raw=d/"raw-face-20261225/fit-motion-ablation-20261225"
 mf=root/"ctc-prefix-fusion-20261224/manifest.json";manifest=json.loads(mf.read_text());fm=orig/"recrop-feature-manifest.json";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 trainmf=r/"manifest.json";train=json.loads(trainmf.read_text());ri=raw/"feature-index.json";oi=r/"official-index.json"
 assert sha(trainmf)==sha(raw/"manifest.json")=="c62ee4ff916187cd516645b8d685564021551bdd2a8c3f1aa09dca978d55e76e"
 assert sha(ri)=="32387c56e8510c7f49c859681f6bb7e9cd256c89276865be3fffe3cb77e768db"
 split=root/"speaker-invariant-20261225/manifest.json";assert sha(split)=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
 assert {x["speaker"] for x in train["rows"]}<=set(json.loads(split.read_text())["split_speakers"]["fit"])
 assert len(train["rows"])==133 and sum(x["condition"]=="real" for x in train["rows"])==117
 for index,folder in ((ri,raw/"features"),(oi,r/"official-features")):
  idx=json.loads(index.read_text());assert idx["manifest_sha"]==sha(trainmf) and [x["row"] for x in idx["records"]]==train["rows"]
  for x in idx["records"]: assert sha(folder/f"{x['index']:03d}.pt")==x["sha"]
 configs={};hashes={};outputs={}
 ids=set(choose(manifest["rows"])) if not a.full else {x["index"] for x in manifest["rows"]}
 for arm in ("A","B"):
  cfg=json.loads((r/f"{arm}-config.json").read_text());configs[arm]=cfg
  assert cfg["source_manifest_sha"]==sha(mf) and cfg["feature_manifest_sha"]==sha(fm) and cfg["train_manifest_sha"]==sha(trainmf) and cfg["official_index_sha"]==sha(oi) and cfg["raw_index_sha"]==sha(ri)
  assert cfg["arm"]==arm and cfg["train_steps"]==266 and cfg["smoke"]==choose(manifest["rows"])
  ckpath=r/f"{arm}-final.pt";hashes[arm]=sha(ckpath);ck=torch.load(ckpath,map_location="cpu",weights_only=True)
  assert ck["n"]==266 and ck["config"]==cfg;h=hashlib.sha256()
  for name,t in ck["bridge"].items():assert torch.isfinite(t).all();h.update(name.encode());h.update(t.contiguous().numpy().tobytes())
  assert h.hexdigest()==ck["weight_sha"]!=cfg["initial_sha"] and sum(x.numel() for x in ck["bridge"].values())==3285888
  folder=r/f"{arm}-results";assert {int(p.stem) for p in folder.glob("*.json")}==ids
  outputs[arm]={int(p.stem):json.loads(p.read_text()) for p in folder.glob("*.json")}
 assert {k:v for k,v in configs["A"].items() if k!="arm"}=={k:v for k,v in configs["B"].items() if k!="arm"}
 groups=collections.defaultdict(list)
 for row in manifest["rows"]:
  i=row["index"]
  if i not in ids:continue
  rp=orig/"qwen-recrop-results"/f"{i:04d}.json";base=json.loads(rp.read_text())["output"]
  vals=[]
  for arm in ("A","B"):
   o=outputs[arm][i];b=o["adaptive"]
   assert o["config"]==configs[arm] and o["checkpoint_sha"]==hashes[arm] and o["baseline_sha"]==sha(rp) and o["feature_sha"]==fr[i]["feature_sha"]
   assert (o["id"],o["condition"],o["tag"],o["ref_n"])==(row["id"],row["condition"],row["tag"],len(row["ref"]))
   assert edit_distance(row["ref"],b["pred"])==b["edits"]
   if i in configs["A"]["smoke"] and arm=="A":assert not differences(o["control"],base)
   vals.append(b)
  assert edit_distance(row["ref"],base["pred"])==base["edits"];groups[row["condition"]].append((len(row["ref"]),base,*vals))
 def metr(data):
  n=sum(x[0] for x in data);z=dict(clips=len(data),chars=n)
  for j,arm in enumerate(("base","A","B"),1):
   e=sum(x[j]["edits"] for x in data);z[arm]=dict(edits=e,cer=100*e/n if n else None,nonempty=sum(bool(x[j]["pred"]) for x in data),noeos=sum(not x[j]["finished"] for x in data),median_seconds=statistics.median(x[j]["seconds"] for x in data))
  return z
 metrics={k:metr(v) for k,v in groups.items()}
 assert [metrics[k]["clips"] for k in ("real","shuffled","still")]==([495,88,64] if a.full else [33,8,8])
 z=metrics["real"];eligible=[arm for arm in ("A","B") if z["base"]["cer"]-z[arm]["cer"]>=2 and z[arm]["noeos"]<=z["base"]["noeos"] and metrics["still"][arm]["nonempty"]<=metrics["still"]["base"]["nonempty"]]
 pairs=groups["real"];result=dict(state="verified",full=a.full,checkpoints=hashes,metrics=metrics,qualified=eligible,full_gate=bool(eligible),B_vs_A_gain=z["A"]["cer"]-z["B"]["cer"],B_better=sum(x[3]["edits"]<x[2]["edits"] for x in pairs),B_worse=sum(x[3]["edits"]>x[2]["edits"] for x in pairs),B_same=sum(x[3]["edits"]==x[2]["edits"] for x in pairs))
 (r/("full-verified-summary.json" if a.full else "pilot-verified-summary.json")).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
