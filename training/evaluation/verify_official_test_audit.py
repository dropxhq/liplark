import argparse,collections,csv,hashlib,json,pathlib,statistics,zlib
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 assert json.loads((r/"status.json").read_text())["state"]=="complete"
 m=json.loads((r/"audit-manifest.json").read_text());mh=sha(r/"audit-manifest.json");assert mh=="caabc1349d8fe019265b5a621a05d0ece6c8d2b0d912c97b7ef12751fe58770e" and len(m["audit"])==42 and m["reserved_count"]==3866
 assert sha(r/"meta_test.csv")==m["meta_sha"] and sha(a.data/"meta_train.csv")==m["train_meta_sha"] and sha(a.data/"meta_valid.csv")==m["val_meta_sha"]
 def read(p):return list(csv.DictReader(p.open(encoding="utf-8-sig")))
 sp=lambda x:x["ID"].split("_")[0]
 test=read(r/"meta_test.csv");assert len(test)==3908 and not {sp(x) for x in test}&{sp(x) for x in read(a.data/"meta_train.csv")+read(a.data/"meta_valid.csv")}
 refs={x["ID"]:normalize(x["TEXT"]) for x in test}
 assert len({x["id"] for x in m["audit"]})==42 and len(collections.Counter(x["speaker"] for x in m["audit"]))==21 and set(collections.Counter(x["speaker"] for x in m["audit"]).values())=={2}
 d=json.loads((r/"download-verified.json").read_text());assert d["manifest_sha"]==mh and d["range_bytes"]<=512*1024*1024
 rec={x["id"]:x for x in d["records"]};fm=json.loads((r/"feature-manifest.json").read_text());assert fm["manifest_sha"]==mh;fr={x["id"]:x for x in fm["rows"]}
 old=json.loads((a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json").read_text())["provenance"];assert fm["native_sha"]==old["native_checkpoint_sha"] and fm["enhanced_sha"]==old["enhanced_checkpoint_sha"]
 ids={x["id"] for x in m["audit"]};assert set(rec)==set(fr)==ids=={x.stem for x in (r/"results").glob("*.json")}
 groups=collections.defaultdict(list)
 for row in m["audit"]:
  i=row["id"];source=rec[i];p=r/"face-clips"/(i+".mp4");assert sha(p)==source["sha256"]==fr[i]["video_sha"] and zlib.crc32(p.read_bytes())&0xffffffff==source["crc"]
  assert sha(r/"features"/(i+".pt"))==fr[i]["feature_sha"]
  o=json.loads((r/"results"/(i+".json")).read_text());t=refs[i];assert o["id"]==i and o["speaker"]==row["speaker"] and o["ref_sha"]==row["ref_sha"]==hashlib.sha256(t.encode()).hexdigest() and o["ref_chars"]==len(t)
  assert o["feature_sha"]==fr[i]["feature_sha"] and o["frames"]==fr[i]["frames"] and o["missing"]==fr[i]["missing"]
  c=o["config"];assert c["bridge_sha"]==old["bridge_sha"] and c["tokenizer_sha"]==old["qwen_tokenizer_sha"] and c["recrop_feature_manifest_sha"]==sha(r/"feature-manifest.json") and (c["beta"],c["width"],c["k"],c["steps"])==(.3,4,16,96)
  assert o["ctc_edits"]==edit_distance(t,o["ctc"]) and o["output"]["edits"]==edit_distance(t,o["output"]["pred"])
  groups["all"].append(o);groups[row["speaker"]].append(o)
 def summarize(rows):
  n=sum(x["ref_chars"] for x in rows);ce=sum(x["ctc_edits"] for x in rows);qe=sum(x["output"]["edits"] for x in rows)
  return dict(clips=len(rows),chars=n,ctc_edits=ce,ctc_cer=100*ce/n,qwen_edits=qe,qwen_cer=100*qe/n,noeos=sum(not x["output"]["finished"] for x in rows),missing=sum(x["missing"] for x in rows),frames=sum(x["frames"] for x in rows),median_seconds=statistics.median(x["output"]["seconds"] for x in rows))
 res={k:summarize(v) for k,v in groups.items()};o=dict(state="verified",manifest_sha=mh,summary=res["all"],speaker={k:v for k,v in res.items() if k!="all"},reserved=3866,range_bytes=d["range_bytes"])
 (r/"audit-verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o["summary"],indent=2))
if __name__=="__main__":main()
