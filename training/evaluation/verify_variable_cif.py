"""Independent CER/gate check for fixed pilot and optional full Exp43."""
import argparse,json,pathlib,collections,statistics,hashlib
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose

def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 r=a.run;cfg=json.loads((r/"config.json").read_text());ref=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";m=json.loads(ref.read_text());assert sha(ref)==cfg["source_manifest_sha"]
 source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";assert sha(fm)==cfg["feature_manifest_sha"];fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 assert cfg["smoke"]==choose(m["rows"]) and cfg["train_manifest_sha"]==sha(r/"train-manifest.json") and cfg["train_steps"]==1088 and cfg["learned_density"]=="768-64-1_variable_CIF" and cfg["beta"]==.3 and cfg["width"]==4 and cfg["k"]==16 and cfg["steps"]==96
 import torch
 torch.set_num_threads(2)
 ck=torch.load(r/"density-final.pt",map_location="cpu",weights_only=True)
 assert ck["config"]==cfg and ck["n"]==1088
 h=hashlib.sha256()
 for name,t in ck["head"].items():
  assert torch.isfinite(t).all();h.update(name.encode());h.update(t.contiguous().numpy().tobytes())
 assert h.hexdigest()==ck["head_sha"] and sum(v.numel() for v in ck["head"].values())==50817
 spec=json.loads((r/"train-manifest.json").read_text());root=a.data/"qwen-asr-vision"
 split=root/"speaker-invariant-20261225/manifest.json";assert sha(split)==spec["split_manifest"]
 fit=set(json.loads(split.read_text())["split_speakers"]["fit"])
 src=root/"historical-projector-20261225/train-manifest.json";assert sha(src)==spec["source_manifest"]
 source_rows={x["row"]["id"]:x for x in json.loads(src.read_text())["rows"]}
 assert len(spec["rows"])==528 and len({x["row"]["id"] for x in spec["rows"]})==528
 assert sum(x["row"]["condition"]=="real" for x in spec["rows"])==512 and sum(x["row"]["condition"]=="still" for x in spec["rows"])==16
 assert all(x==source_rows[x["row"]["id"]] and x["row"]["split"]=="train" and x["row"]["id"].split("_")[0] in fit for x in spec["rows"])
 assert len({x["row"]["id"].split("_")[0] for x in spec["rows"] if x["row"]["condition"]=="real"})==144
 ids=set(cfg["smoke"]) if not a.full else {x["index"] for x in m["rows"]};assert {int(p.stem) for p in (r/"results").glob("*.json")}==ids
 groups=collections.defaultdict(list);sp=collections.defaultdict(list)
 for row in m["rows"]:
  k=row["index"]
  if k not in ids:continue
  stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(rp.read_text())["output"];o=json.loads((r/"results"/(stem+".json")).read_text());b=o["adaptive"]
  assert o["config"]==cfg and o["checkpoint_sha"]==sha(r/"density-final.pt") and o["baseline_sha"]==sha(rp) and o["feature_sha"]==fr[k]["feature_sha"] and (o["id"],o["condition"],o["tag"],o["ref_n"])==(row["id"],row["condition"],row["tag"],len(row["ref"]))
  assert max(1,round(b["base_visual_tokens"]*.65))<=b["visual_tokens"]<=max(1,round(b["base_visual_tokens"]*1.35))
  assert edit_distance(row["ref"],b["pred"])==b["edits"] and edit_distance(row["ref"],base["pred"])==base["edits"]
  if k in cfg["smoke"]:assert not differences(o["control"],base)
  x=(len(row["ref"]),base,b);groups[row["condition"]].append(x)
  if row["condition"]=="real":sp[row["id"].split("_")[0]].append(x)
 def metr(rows):
  n=sum(x[0] for x in rows);d=dict(clips=len(rows),chars=n)
  for arm,i in (("uniform",1),("warped",2)):
   e=sum(x[i]["edits"] for x in rows);d[arm]=dict(edits=e,cer=100*e/n if n else None,nonempty=sum(bool(x[i]["pred"])for x in rows),noeos=sum(not x[i]["finished"] for x in rows),median_seconds=statistics.median(x[i]["seconds"] for x in rows))
  return d
 metrics={k:metr(v) for k,v in groups.items()};assert [metrics[k]["clips"] for k in ("real","shuffled","still")]==([495,88,64] if a.full else [33,8,8])
 z=metrics["real"];gain=z["uniform"]["cer"]-z["warped"]["cer"];better=sum(x[2]["edits"]<x[1]["edits"] for x in groups["real"]);worse=sum(x[2]["edits"]>x[1]["edits"] for x in groups["real"])
 qualified=gain>=2 and metrics["still"]["warped"]["nonempty"]<=metrics["still"]["uniform"]["nonempty"] and z["warped"]["noeos"]<=z["uniform"]["noeos"]
 o=dict(state="verified",full=a.full,checkpoint_sha=sha(r/"density-final.pt"),config_sha=sha(r/"config.json"),metrics=metrics,speaker={k:metr(v) for k,v in sp.items()},gain_pp=gain,better=better,worse=worse,same=z["clips"]-better-worse,qualified=qualified)
 (r/("full-verified-summary.json" if a.full else "pilot-verified-summary.json")).write_text(json.dumps(o,indent=2));print(json.dumps({k:v for k,v in o.items() if k!="speaker"},indent=2))
if __name__=="__main__":main()
