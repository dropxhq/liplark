"""Independent Exp62 paired result verification and preregistered gate."""
import argparse,collections,hashlib,json,pathlib,statistics
import numpy as np
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_qwen_beam import repeated_character_excess
def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 cfg=load(r/"eval-config.json");assert load(r/"eval-completed.json")==dict(state="complete",count=362,config=cfg)
 assert load(r/"parity.json")["state"]=="passed"
 assert cfg["manifest_sha"]==sha(r/"internal-dev-manifest.json") and cfg["feature_manifest_sha"]==sha(r/"internal-feature-manifest.json")
 assert cfg["penalties"]==[0.,1.] and cfg["beta"]==.3 and cfg["width"]==4 and cfg["k"]==16 and cfg["max_decode"]==96
 f={x["index"]:x for x in load(r/"internal-feature-manifest.json")["rows"]};rows=load(r/"internal-dev-manifest.json")["rows"]
 neg=[dict(x,condition="feature_shuffled") for x in rows if x["index"] in cfg["negative_indices"]];assert len(neg)==30
 rows=rows+neg;assert len(rows)==362
 expected={f'{x["condition"]}-{x["index"]:04d}.json' for x in rows};assert expected=={p.name for p in (r/"paired").glob("*.json")}
 groups=collections.defaultdict(list)
 for x in rows:
  o=load(r/"paired"/f'{x["condition"]}-{x["index"]:04d}.json')
  assert o["config"]==cfg and o["id"]==x["id"] and o["index"]==x["index"] and o["condition"]==x["condition"] and o["ref_sha"]==hashlib.sha256(x["ref"].encode()).hexdigest() and o["feature_sha"]==f[x["index"]]["feature_sha"]
  assert len(o["arms"])==2
  for v in o["arms"]:
   assert v["edits"]==edit_distance(x["ref"],v["pred"]) and v["repeat_excess"]==repeated_character_excess(v["pred"])
   assert len(v["tokens"])<=96 and (not v["finished"] or not v["exhausted"] and not v["incomplete_utf8"])
  groups[x["condition"]].append((x,o["arms"]))
 def agg(g,i):
  s=[(x,v[i]) for x,v in g];n=sum(len(x["ref"]) for x,v in s);e=sum(v["edits"] for x,v in s)
  return dict(n=len(s),chars=n,edits=e,cer=100*e/n if n else None,unfinished=sum(not v["finished"] for x,v in s),nonempty=sum(bool(v["pred"]) for x,v in s),repeat_excess=sum(v["repeat_excess"] for x,v in s),repeat_clips=sum(v["repeat_excess"]>0 for x,v in s),median_s=statistics.median(v["seconds"] for x,v in s))
 scores={k:[agg(g,0),agg(g,1)] for k,g in groups.items()};real=groups["real"];assert len(real)==300 and len(groups["still"])==32
 sp=collections.defaultdict(lambda:[0,0])
 for x,v in real:sp[x["speaker"]][0]+=v[0]["edits"]-v[1]["edits"];sp[x["speaker"]][1]+=len(x["ref"])
 assert len(sp)==15
 z=np.array(list(sp.values()));idx=np.random.default_rng(620127).integers(0,len(z),(10000,len(z)));ci=np.quantile(100*z[idx,0].sum(1)/z[idx,1].sum(1),[.025,.975]).tolist()
 A,B=scores["real"];d=100*(A["edits"]-B["edits"])/A["chars"];gate=A["unfinished"]>B["unfinished"] and d>=-.2 and scores["still"][1]["nonempty"]==0
 out=dict(state="verified",scores=scores,paired_gain_pp=d,ci=ci,speakers_improved=sum(a>0 for a,n in sp.values()),true_eos_gate=gate,notes="feature-shuffled negative is not pixel-shuffled data")
 (r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
