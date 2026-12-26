import argparse,collections,json,pathlib,statistics
from .cer import edit_distance
from .ctc_prefix_experiment import sha
from .prefix_kv_audit import differences
from . import verify_nbest_oracle_audit
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 mfile=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";m=json.loads(mfile.read_text());assert sha(mfile)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
 am=r/"audit-manifest.json";assert sha(am)=="6463fa5e301dede8b8a7b8eaeeb4f9464dd13750d5264c291af2554716089baf";a0=json.loads(am.read_text());assert a0["manifest_sha"]==sha(mfile)
 pilot=set(a0["real"]+a0["negative"]);extra={row["index"] for row in m["rows"]}-pilot;assert len(pilot)==115 and len(extra)==532
 assert pilot=={int(p.stem) for p in (r/"results").glob("*.json")} and extra=={int(p.stem) for p in (r/"full-extra-results").glob("*.json")}
 source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 source_summary=json.loads((source/"qwen-verified-summary.json").read_text());assert source_summary
 groups=collections.defaultdict(list);speakers=collections.defaultdict(list)
 for row in m["rows"]:
  k=row["index"];stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(rp.read_text())["output"]
  o=json.loads((r/("results" if k in pilot else "full-extra-results")/(stem+".json")).read_text());assert o["baseline_sha"]==sha(rp) and o["feature_sha"]==fr[k]["feature_sha"] and o["ref_n"]==len(row["ref"]) and o["id"]==row["id"] and o["condition"]==row["condition"]
  c=o["config"];assert c["source_manifest_sha"]==sha(mfile) and c["audit_manifest_sha"]==sha(am) and c["bridge_sha"]==m["provenance"]["bridge_sha"] and c["recrop_feature_manifest_sha"]==sha(fm) and (c["beta"],c["widths"],c["k"],c["steps"])==(.3,[4,12],16,96)
  assert not differences(o["a4"]["top"],base)
  assert edit_distance(row["ref"],base["pred"])==base["edits"]
  b=o["a12"];cs=b["candidates"];assert 1<=len(cs)<=12 and cs[0]["pred"]==b["top"]["pred"] and cs[0]["edits"]==b["top"]["edits"]
  assert all(edit_distance(row["ref"],x["pred"])==x["edits"] for x in cs) and all(x["score"]>=y["score"] for x,y in zip(cs,cs[1:]))
  eligible=[x for x in cs if x["finished"] and not x["incomplete_utf8"]];b["oracle_edits"]=min([b["top"]["edits"]]+[x["edits"] for x in eligible])
  groups[row["condition"]].append(o)
  if row["condition"]=="real":speakers[row["id"].split("_")[0]].append(o)
 def summarize(rr):
  n=sum(x["ref_n"] for x in rr);a=[x["a4"]["top"] for x in rr];b=[x["a12"]["top"] for x in rr];out=dict(clips=len(rr),chars=n)
  for w,ls in ((4,a),(12,b)):
   ed=sum(x["edits"] for x in ls);out[f"w{w}"]=dict(edits=ed,cer=100*ed/n if n else None,noeos=sum(not x["finished"] for x in ls),nonempty=sum(bool(x["pred"]) for x in ls),median_seconds=statistics.median(x["seconds"] for x in ls))
  out["improved"]=sum(x["edits"]>y["edits"] for x,y in zip(a,b));out["worse"]=sum(x["edits"]<y["edits"] for x,y in zip(a,b));out["oracle_w12"]=100*sum(x["a12"]["oracle_edits"] for x in rr)/n if n else None
  return out
 res={k:summarize(v) for k,v in groups.items()};assert [res[k]["clips"] for k in ("real","shuffled","still")]==[495,88,64];assert res["real"]["w4"]["edits"]==10575 and res["real"]["chars"]==19730
 o=dict(state="verified",metrics=res,speakers={k:summarize(v) for k,v in speakers.items()},pilot_reused=115,new=532,manifest_sha=sha(mfile))
 (r/"full-verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
if __name__=="__main__":main()
