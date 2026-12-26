"""Recompute matched Exp39 final Qwen CER and static/sequence controls."""
import argparse,collections,hashlib,json,pathlib,statistics
from training.evaluation.cer import edit_distance,normalize
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import checked_reference,differences
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 run=a.run;root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";mf=ref/"manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
 m=json.loads(mf.read_text());pr=m["provenance"];fm=run/"recrop-feature-manifest.json";fmh=sha(fm);features={x["index"]:x for x in json.loads(fm.read_text())["rows"]};assert len(features)==647
 conf=dict(source_manifest_sha=mh,recrop_feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],tokenizer_sha=pr["qwen_tokenizer_sha"],beta=.3,width=4,k=16,steps=96)
 audit=run/"qwen-official-smoke";assert len(list(audit.glob("*.json")))==15
 outdir=run/"qwen-recrop-results";assert len(list(outdir.glob("*.json")))==647
 buckets=collections.defaultdict(list);speaker=collections.defaultdict(list);sensitivity=collections.defaultdict(list);paired=[];synthetic=[]
 speed=root/"prefix-kv-20261224/batch-full/full"
 for r in m["rows"]:
  k=r["index"];stem=f"{k:04d}";rp=ref/"full"/(stem+".json");reference=checked_reference(mh,r,json.loads(rp.read_text()))["arms"][2];base=reference
  if k in m["smoke"]:
   q=json.loads((audit/(stem+".json")).read_text());assert q["config"]==conf and q["reference_sha"]==sha(rp) and not differences(q["output"],base)
  speedrow=json.loads((speed/(stem+".json")).read_text());assert speedrow["manifest_sha"]==mh and speedrow["reference_sha"]==sha(rp) and not differences(base,speedrow["comparisons"][2]["cached"])
  o=json.loads((outdir/(stem+".json")).read_text());feat=features[k]
  assert o["config"]==conf and (o["index"],o["id"],o["tag"],o["condition"])==(k,r["id"],r["tag"],r["condition"]) and o["feature_sha"]==feat["feature_sha"] and o["n"]==len(r["ref"]) and o["ref_sha"]==hashlib.sha256(r["ref"].encode()).hexdigest() and o["missing"]==feat["missing"] and o["frames"]==feat["frames"]
  b=o["output"];assert b["beta"]==.3 and b["edits"]==edit_distance(r["ref"],b["pred"])
  if r["id"] in ("still_01","still_02","still_03"):assert not differences(base,b);synthetic.append(k)
  item=dict(n=len(r["ref"]),old=base,new=b,old_kv_seconds=speedrow["comparisons"][2]["cached"]["seconds"],missing=o["missing"])
  buckets[r["condition"]].append(item)
  if r["condition"]=="real":
   speaker[r["id"].split("_")[0]].append(item);paired.append((base["edits"],b["edits"]));sensitivity["no_missing" if o["missing"]==0 else "missing"].append(item)
 def summary(rows):
  n=sum(x["n"] for x in rows);result=dict(clips=len(rows),chars=n)
  for arm in ("old","new"):
   e=sum(x[arm]["edits"] for x in rows);result[arm]=dict(edits=e,cer=100*e/n if n else None,nonempty=sum(bool(x[arm]["pred"]) for x in rows),noeos=sum(not x[arm]["finished"] for x in rows),exact=sum(x[arm]["edits"]==0 for x in rows),median_seconds=statistics.median(x[arm]["seconds"] if arm=="new" else x["old_kv_seconds"] for x in rows),incomplete_utf8=sum(x[arm]["incomplete_utf8"] for x in rows))
  return result
 metrics={k:summary(v) for k,v in buckets.items()}
 assert [metrics[k]["clips"] for k in ("real","shuffled","still")]==[495,88,64] and metrics["real"]["chars"]==19730 and metrics["real"]["old"]["edits"]==11376 and len(synthetic)==3
 result=dict(state="verified",manifest_sha=mh,recrop_feature_manifest_sha=fmh,clips=647,official_smoke=15,synthetic_unchanged=synthetic,metrics=metrics,per_speaker={k:summary(v) for k,v in speaker.items()},sensitivity={k:summary(v) for k,v in sensitivity.items()},better=sum(b<a for a,b in paired),worse=sum(b>a for a,b in paired),same=sum(b==a for a,b in paired))
 (run/"qwen-verified-summary.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ("per_speaker","sensitivity")},indent=2))
if __name__=="__main__":main()
