"""Exp51: independent paired verification and speaker-level bootstrapped intervals."""
import argparse,collections,json,pathlib,statistics,hashlib,random
from .ctc_prefix_experiment import sha
from .prefix_kv_audit import differences
from .cer import edit_distance
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 mf=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";m=json.loads(mf.read_text());pm=r/"pilot-manifest.json";audit=json.loads(pm.read_text());assert sha(pm)=="b42b8f1a04641457bc5a8e5da3a49f49096c2de50f7c6608b43796753f025bc0" and audit["source_sha"]==sha(mf)
 ids=set(audit["real"]+audit["shuffled"]+audit["still"]);assert ids=={int(p.stem) for p in (r/"results").glob("*.json")}=={int(p.stem) for p in (r/"features").glob("*.json")}
 source=r.parent/"crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";assert sha(fm)==audit["features_sha"];fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 cd=json.loads((r/"candidate.json").read_text());groups=collections.defaultdict(list);speaker=collections.defaultdict(list)
 for row in m["rows"]:
  k=row["index"]
  if k not in ids:continue
  stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(rp.read_text())["output"];o=json.loads((r/"results"/(stem+".json")).read_text());n=json.loads((r/"features"/(stem+".json")).read_text())
  assert o["baseline_sha"]==sha(rp) and o["old_sha"]==fr[k]["feature_sha"] and o["new_sha"]==n["feature_sha"]==sha(r/"features"/(stem+".pt"))
  assert (o["id"],o["condition"],o["ref_n"],o["ref_sha"])==(row["id"],row["condition"],len(row["ref"]),hashlib.sha256(row["ref"].encode()).hexdigest())
  c=o["config"];assert c["candidate_sha"]==cd["candidate_sha"] and c["pilot_sha"]==sha(pm) and c["recrop_feature_manifest_sha"]==sha(fm) and (c["beta"],c["width"],c["k"],c["steps"])==(.3,4,16,96)
  assert set(o["arms"])==set("ABCD") and not differences(o["arms"]["A"],base)
  assert all(edit_distance(row["ref"],q["pred"])==q["edits"] for q in o["arms"].values())
  assert o["ctc_old"]==fr[k]["ctc_pred"] and o["ctc_new"]==n["ctc_pred"]
  o["ctc_edits"]=[edit_distance(row["ref"],o["ctc_old"]),edit_distance(row["ref"],o["ctc_new"])]
  groups[row["condition"]].append(o)
  if row["condition"]=="real":speaker[row["id"].split("_")[0]].append(o)
 def summarize(rows):
  count=sum(o["ref_n"] for o in rows);z=dict(clips=len(rows),chars=count)
  for key in "ABCD":
   oo=[o["arms"][key] for o in rows];ed=sum(x["edits"] for x in oo);z[key]=dict(edits=ed,cer=100*ed/count if count else None,noeos=sum(not x["finished"] for x in oo),nonempty=sum(bool(x["pred"]) for x in oo),median_seconds=statistics.median(x["seconds"] for x in oo),improved=sum(o["arms"][key]["edits"]<o["arms"]["A"]["edits"] for o in rows),worse=sum(o["arms"][key]["edits"]>o["arms"]["A"]["edits"] for o in rows))
  z["ctc"]=[sum(o["ctc_edits"][i] for o in rows)*100/count if count else None for i in range(2)]
  return z
 res={k:summarize(v) for k,v in groups.items()};assert [res[k]["clips"] for k in ("real","shuffled","still")]==[33,8,8] and len(speaker)==11
 sp={k:summarize(v) for k,v in speaker.items()};rng=random.Random(510026);ci={}
 for key in "BCD":
  draws=[]
  for _ in range(2000):
   chosen=rng.choices(list(sp.values()),k=len(sp));draws.append(100*sum(z["A"]["edits"]-z[key]["edits"] for z in chosen)/sum(z["chars"] for z in chosen))
  draws.sort();ci[key]=[draws[49],draws[1949]]
 qualified=[k for k in "BCD" if res["real"]["A"]["cer"]-res["real"][k]["cer"]>=2 and res["real"][k]["noeos"]<=res["real"]["A"]["noeos"] and res["still"][k]["nonempty"]<=res["still"]["A"]["nonempty"]]
 o=dict(state="verified",metrics=res,speakers=sp,speaker_cluster_bootstrap_gain_ci95=ci,qualified=qualified,candidate_sha=cd["candidate_sha"],manifest_sha=sha(pm));(r/"pilot-verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,ensure_ascii=False))
if __name__=="__main__":main()
