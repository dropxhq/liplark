"""Independent CER/gate check for fixed pilot and optional full Exp42."""
import argparse,json,pathlib,collections,statistics
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose

def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 r=a.run;cfg=json.loads((r/"config.json").read_text());ref=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";m=json.loads(ref.read_text());assert sha(ref)==cfg["source_manifest_sha"]
 source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";assert sha(fm)==cfg["feature_manifest_sha"];fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 assert cfg["smoke"]==choose(m["rows"]) and cfg["extra"]==8 and cfg["proposal"]=="exact_ctc_prefix_single_char" and cfg["beta"]==.3 and cfg["width"]==4 and cfg["k"]==16 and cfg["steps"]==96
 ids=set(cfg["smoke"]) if not a.full else {x["index"] for x in m["rows"]};assert {int(p.stem) for p in (r/"results").glob("*.json")}==ids
 groups=collections.defaultdict(list);sp=collections.defaultdict(list)
 for row in m["rows"]:
  k=row["index"]
  if k not in ids:continue
  stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(rp.read_text())["output"];o=json.loads((r/"results"/(stem+".json")).read_text());b=o["adaptive"]
  assert o["config"]==cfg and o["baseline_sha"]==sha(rp) and o["feature_sha"]==fr[k]["feature_sha"] and (o["id"],o["condition"],o["tag"],o["ref_n"])==(row["id"],row["condition"],row["tag"],len(row["ref"]))
  assert b["proposal_calls"]>0 and 0<=b["proposal_added"]<=8*b["proposal_calls"]
  assert edit_distance(row["ref"],b["pred"])==b["edits"] and edit_distance(row["ref"],base["pred"])==base["edits"]
  if k in cfg["smoke"]:assert not differences(o["control"],base)
  x=(len(row["ref"]),base,b);groups[row["condition"]].append(x)
  if row["condition"]=="real":sp[row["id"].split("_")[0]].append(x)
 def metr(rows):
  n=sum(x[0] for x in rows);d=dict(clips=len(rows),chars=n)
  for arm,i in (("top16",1),("ctc_extra8",2)):
   e=sum(x[i]["edits"] for x in rows);d[arm]=dict(edits=e,cer=100*e/n if n else None,nonempty=sum(bool(x[i]["pred"])for x in rows),noeos=sum(not x[i]["finished"] for x in rows),median_seconds=statistics.median(x[i]["seconds"] for x in rows))
  return d
 metrics={k:metr(v) for k,v in groups.items()};assert [metrics[k]["clips"] for k in ("real","shuffled","still")]==([495,88,64] if a.full else [33,8,8])
 z=metrics["real"];gain=z["top16"]["cer"]-z["ctc_extra8"]["cer"];better=sum(x[2]["edits"]<x[1]["edits"] for x in groups["real"]);worse=sum(x[2]["edits"]>x[1]["edits"] for x in groups["real"])
 qualified=gain>=2 and metrics["still"]["ctc_extra8"]["nonempty"]<=metrics["still"]["top16"]["nonempty"] and z["ctc_extra8"]["noeos"]<=z["top16"]["noeos"]
 o=dict(state="verified",full=a.full,config_sha=sha(r/"config.json"),metrics=metrics,speaker={k:metr(v) for k,v in sp.items()},gain_pp=gain,better=better,worse=worse,same=z["clips"]-better-worse,qualified=qualified)
 (r/("full-verified-summary.json" if a.full else "pilot-verified-summary.json")).write_text(json.dumps(o,indent=2));print(json.dumps({k:v for k,v in o.items() if k!="speaker"},indent=2))
if __name__=="__main__":main()
