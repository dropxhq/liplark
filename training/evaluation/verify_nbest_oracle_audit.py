import argparse,collections,json,pathlib,statistics
from .cer import edit_distance
from .ctc_prefix_experiment import sha
from .prefix_kv_audit import differences
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 mfile=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";m=json.loads(mfile.read_text())
 am=r/"audit-manifest.json";assert sha(am)=="6463fa5e301dede8b8a7b8eaeeb4f9464dd13750d5264c291af2554716089baf";a0=json.loads(am.read_text());assert a0["manifest_sha"]==sha(mfile)
 ids=set(a0["real"]+a0["negative"]);assert ids=={int(p.stem) for p in (r/"results").glob("*.json")}
 source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 groups=collections.defaultdict(list)
 for row in m["rows"]:
  k=row["index"]
  if k not in ids:continue
  stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(rp.read_text())["output"];o=json.loads((r/"results"/(stem+".json")).read_text());assert o["baseline_sha"]==sha(rp) and o["feature_sha"]==fr[k]["feature_sha"] and o["ref_n"]==len(row["ref"]) and o["id"]==row["id"] and o["condition"]==row["condition"]
  c=o["config"];assert c["audit_manifest_sha"]==sha(am) and c["bridge_sha"]==m["provenance"]["bridge_sha"] and c["recrop_feature_manifest_sha"]==sha(fm) and (c["beta"],c["widths"],c["k"],c["steps"])==(.3,[4,12],16,96)
  assert not differences(o["a4"]["top"],base)
  for width in (4,12):
   b=o[f"a{width}"];cs=b["candidates"];assert 1<=len(cs)<=width and cs[0]["pred"]==b["top"]["pred"] and cs[0]["edits"]==b["top"]["edits"]
   assert all(edit_distance(row["ref"],x["pred"])==x["edits"] for x in cs)
   assert all(x["score"]>=y["score"] for x,y in zip(cs,cs[1:]))
   # Oracle is non-deployable: choose a complete valid candidate by true reference; if none complete, use actual top1.
   eligible=[x for x in cs if x["finished"] and not x["incomplete_utf8"]];b["oracle_edits"]=min([b["top"]["edits"]]+[x["edits"] for x in eligible]);b["n_distinct_complete"]=len({x["pred"] for x in eligible})
  groups[row["condition"]].append(o)
 def summarize(rows):
  n=sum(x["ref_n"] for x in rows);res=dict(clips=len(rows),chars=n)
  for width in (4,12):
   rr=[x[f"a{width}"] for x in rows];ed=sum(x["top"]["edits"] for x in rr);oracle=sum(x["oracle_edits"] for x in rr)
   res[f"w{width}"]=dict(edits=ed,cer=100*ed/n if n else None,oracle_edits=oracle,oracle_cer=100*oracle/n if n else None,noeos=sum(not x["top"]["finished"] for x in rr),nonempty=sum(bool(x["top"]["pred"]) for x in rr),median_distinct_complete=statistics.median(x["n_distinct_complete"] for x in rr),median_seconds=statistics.median(x["top"]["seconds"] for x in rr))
  return res
 res={k:summarize(v) for k,v in groups.items()};assert [res[k]["clips"] for k in ("real","shuffled","still")]==[99,8,8]
 real=res["real"];gap=real["w4"]["cer"]-real["w12"]["oracle_cer"];o=dict(state="verified",manifest_sha=sha(am),metrics=res,oracle_headroom_pp=gap,ranking_hypothesis=gap>=8)
 (r/"audit-verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
if __name__=="__main__":main()
