"""Independent fixed internal-dev scoring/audit of CUDA Exp63 checkpoint outputs."""
import argparse,collections,hashlib,json,pathlib,random,statistics
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import edit_distance,normalize
from training.evaluation.ctc_qwen_beam import repeated_character_excess
from training.experiments.recrop_scale_ctc import write
def load(p):return json.loads(p.read_text())
def boot(rows,a,b):
 by=collections.defaultdict(lambda:[0,0])
 for row,arms in rows:
  by[row["speaker"]][0]+=arms[a]["edits"]-arms[b]["edits"];by[row["speaker"]][1]+=len(row["ref"])
 s=list(by);rng=random.Random(630127);draw=[]
 for _ in range(10000):
  v=[by[rng.choice(s)] for _ in s];draw.append(100*sum(x[0] for x in v)/sum(x[1] for x in v))
 draw.sort();return [draw[250],draw[9749]],sum(x[0]>0 for x in by.values())
def main():
 p=argparse.ArgumentParser();p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run;inner=r.parent/"repetition-grounding-20261227";old=r.parent/"visual-bridge-transfer-20261227"
 import torch
 torch.set_num_threads(2)
 done=load(r/"cuda-internal-complete.json");cfg=done["config"];assert done["state"]=="complete" and done["count"]==362 and cfg["phase"]=="internal" and "2080 Ti" in cfg["device"]
 assert cfg["beta"]==.3 and cfg["width"]==4 and cfg["k"]==16 and cfg["max_decode"]==96 and cfg["penalty"]==0
 sm=[load(r/f"{arm}-smoke-result.json") for arm in ("A","B")];assert sm[0]["initial_sha"]==sm[1]["initial_sha"] and all(x["state"]=="passed" and x["steps"]==100 and x["initial_sha"]!=x["final_sha"] for x in sm)
 assert cfg["checkpoints"]==[sha(old/"B-final.pt"),sha(r/"A-final.pt"),sha(r/"B-final.pt")]
 for arm,s in zip(("A","B"),sm):
  ck=torch.load(r/f"{arm}-final.pt",map_location="cpu",weights_only=True)
  conf=ck["config"];assert ck["n"]==6336 and conf==s["config"] and conf["arm"]==arm and conf["count_sha"]==sha(r/"count.pt") and conf["dtype"]=="float32"
  h=hashlib.sha256()
  for k,v in ck["bridge"].items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
  assert h.hexdigest()==ck["bridge_weight_sha"] and h.hexdigest()!=s["initial_sha"]
  del ck
 mf=inner/"internal-dev-manifest.json";fm=inner/"internal-feature-manifest.json";assert cfg["manifest_sha"]==sha(mf) and cfg["feature_sha"]==sha(fm)
 fr={v["index"]:v for v in load(fm)["rows"]};rows=load(mf)["rows"];bys=collections.defaultdict(list)
 for x in rows:
  if x["condition"]=="real":bys[x["speaker"]].append(x)
 neg=[dict(x,condition="feature_shuffled") for s,v in sorted(bys.items()) for x in sorted(v,key=lambda x:hashlib.sha256(("620127:"+x["id"]).encode()).hexdigest())[:2]]
 assert cfg["negative_indices"]==[x["index"] for x in neg]
 rows+=neg;out=r/"cuda-internal";assert len(list(out.glob("*.json")))==len(rows)==362
 groups=collections.defaultdict(list);diffs=0;old_edits=0
 for x in rows:
  i=x["index"];fname=f'{x["condition"]}-{i:04d}.json';z=load(out/fname);assert z["config"]==cfg and z["index"]==i and z["id"]==x["id"] and z["condition"]==x["condition"] and z["ref_sha"]==hashlib.sha256(x["ref"].encode()).hexdigest() and z["feature_sha"]==fr[i]["feature_sha"]
  assert sha(inner/"internal-features"/f"{i:04d}.pt")==z["feature_sha"]
  arms=z["arms"];assert len(arms)==3 and arms[1]["visual_tokens"]==arms[2]["visual_tokens"]
  assert arms[1]["memory"]["memory"]==arms[1]["visual_tokens"] and arms[2]["memory"]["memory"]==fr[i]["frames"]
  for y in arms:assert y["pred"]==normalize(y["pred"]) and y["edits"]==edit_distance(x["ref"],y["pred"]) and y["repeat_excess"]==repeated_character_excess(y["pred"]) and y["seconds"]>=0
  prev=load(inner/"paired"/fname)["arms"][0]
  if x["condition"]=="real":diffs+=arms[0]["pred"]!=prev["pred"];old_edits+=prev["edits"]
  groups[x["condition"]].append((x,arms))
 scores={}
 for k,v in groups.items():
  nchar=sum(len(x["ref"]) for x,_ in v);scores[k]=[]
  for n in range(3):
   w=[y[n] for _,y in v];e=sum(j["edits"] for j in w)
   scores[k].append(dict(n=len(w),chars=nchar,edits=e,cer=(100*e/nchar if nchar else None),unfinished=sum(not j["finished"] for j in w),nonempty=sum(bool(j["pred"]) for j in w),median_s=statistics.median(j["seconds"] for j in w),repeat_excess=sum(j["repeat_excess"] for j in w),median_visual_tokens=statistics.median(j["visual_tokens"] for j in w)))
 real=scores["real"];ba=real[1]["cer"]-real[2]["cer"];bc=real[0]["cer"]-real[2]["cer"];ci,improved=boot(groups["real"],1,2)
 gate=ba>=1 and bc>=1 and ci[0]>0 and scores["still"][2]["nonempty"]==0 and real[2]["unfinished"]<=real[0]["unfinished"]
 result=dict(state="verified",scores=scores,b_vs_a_pp=ba,b_vs_incumbent_pp=bc,paired_speaker_ci=ci,speakers_improved_b_vs_a=improved,incumbent_mac_edits=old_edits,incumbent_different_outputs=diffs,gate=gate,config=cfg)
 write(r/"cuda-verified-summary.json",result);print(json.dumps(result,indent=2))
if __name__=="__main__":main()
