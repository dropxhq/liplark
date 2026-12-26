"""Independent verification of one stage's visual-only CTC learning curve."""
import argparse,collections,csv,hashlib,json,pathlib,statistics
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha,atomic_json
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["A","B"],required=True);a=p.parse_args();r=a.run
 assert json.loads((r/"visual-status.json").read_text())["state"]=="complete"
 mh=sha(r/"manifest.json");assert mh=="ae2ee2b6e84863307cb32cef410bbc764d358b3b744542d31cadcf30eb07749b"
 m=json.loads((r/"manifest.json").read_text());src=r.parent/"visual-scale-4096-20261225";assert sha(src/"manifest.json")==m["source_sha"] and sha(src/"B-visual-final.pt")==m["start_sha"]
 assert json.loads((r/"preflight-verified.json").read_text())["manifest_sha"]==mh
 assert not {x["speaker"] for x in m["fit"]+m["still"]}&{x["speaker"] for x in m["dev"]+m["devstill"]}
 rows=[dict(x,condition=c) for k,c in (("dev","real"),("devstill","still")) for x in m[k]];ids={x["id"] for x in rows};assert len(ids)==332
 with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
 assert set(texts)==ids
 import torch
 torch.set_num_threads(2);base=torch.load(src/"B-visual-final.pt",weights_only=True,map_location="cpu");assert base["n"]==4160
 base_last={"0."+k.split(".",1)[1]:v for k,v in base["blocks"].items() if k.startswith("1.")}
 if a.arm=="B":
  base=torch.load(r/"A-visual-final.pt",weights_only=True,map_location="cpu");base_last=base["blocks"]
 path=r/f"{a.arm}-visual-final.pt";ck=torch.load(path,weights_only=True,map_location="cpu");cfg=ck["config"]
 assert ck["n"]==cfg["steps"]==2080 and cfg["manifest"]==mh and cfg["start_sha"]==m["start_sha"] and cfg["arm"]==a.arm
 if a.arm=="B":assert cfg["phaseA_sha"]==sha(r/"A-visual-final.pt")
 for k,b in (("head",base["head"]),("blocks",base_last)):
  assert set(ck[k])==set(b) and any(not torch.equal(ck[k][x],b[x]) for x in b) and all(torch.isfinite(v).all() for v in ck[k].values())
 folder=r/f"{a.arm}-ctc-dev";assert {x.stem for x in folder.glob("*.json")}==ids;groups=collections.defaultdict(list)
 for row in rows:
  i=row["id"];v=json.loads((folder/(i+".json")).read_text());ref=texts[i] if row["condition"]=="real" else ""
  assert v["id"]==i and v["speaker"]==row["speaker"] and v["condition"]==row["condition"] and v["config"]==cfg and v["ref_chars"]==len(ref)
  assert v["edits"]==edit_distance(ref,v["pred"]) and v["nonempty"]==bool(v["pred"]) and hashlib.sha256(texts[i].encode()).hexdigest()==row["text_sha"]
  groups[row["condition"]].append(v)
  if row["condition"]=="real":groups[row["speaker"]].append(v)
 def summarize(v):
  n=sum(x["ref_chars"] for x in v);ed=sum(x["edits"] for x in v);return dict(clips=len(v),chars=n,edits=ed,cer=100*ed/n if n else None,nonempty=sum(x["nonempty"] for x in v),exact=sum(x["edits"]==0 for x in v))
 metrics={k:summarize(v) for k,v in groups.items()};assert metrics["real"]["chars"]==13372
 gain=62.30930296141191-metrics["real"]["cer"]
 # exact historical 8332 edits
 gain=100*8332/13372-metrics["real"]["cer"]
 o=dict(state="verified",arm=a.arm,checkpoint_sha=sha(path),metrics=metrics,macro=statistics.mean(v["cer"] for k,v in metrics.items() if k not in ("real","still")),gain_pp=gain,qualified=gain>=2 and metrics["still"]["nonempty"]==0,continue_stageB=gain>=-2 and metrics["still"]["nonempty"]==0)
 atomic_json(r/f"{a.arm}-verified-summary.json",o);print(json.dumps(o,ensure_ascii=False))
if __name__=="__main__":main()
