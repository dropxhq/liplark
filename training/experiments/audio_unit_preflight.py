"""Exp49: fit-only acoustic unit codebook and CTC label feasibility, no hard time alignment."""
from training.storage import save_checkpoint
import argparse,collections,csv,hashlib,json,os,pathlib,random,statistics
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
 import torch
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 root=a.data/"qwen-asr-vision";sp=root/"speaker-invariant-20261225/manifest.json";assert sha(sp)=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
 split=json.loads(sp.read_text())["split_speakers"];print("SPLIT",[(k,len(v)) for k,v in split.items()],flush=True)
 fit=set(split["fit"]);assert len(fit)==145 and not fit.intersection(split["dev"]+split["locked"])
 met=a.data/"meta_train.csv"
 with met.open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"].split("_")[0] in fit}
 pools=collections.defaultdict(list);seen=set();drops=collections.Counter()
 paths=sorted((root/"align10k-20261222").glob("new_shard_*.pt"));assert paths
 for n,p in enumerate(paths):
  guard(a.run)
  rows=torch.load(p,map_location="cpu",weights_only=True)
  for x in rows:
   i=x["id"];s=x["speaker"];assert s==i.split("_")[0]
   if s not in fit:continue
   if i in seen:continue
   seen.add(i)
   if i not in texts or normalize(x["text"])!=texts[i]:drops["ref_mismatch"]+=1;continue
   if abs(x["delta"])>.2:drops["duration"]+=1;continue
   v=x["a"];frames=x["f"].shape[1]
   if v.ndim!=3 or v.shape[0]!=1 or v.shape[-1]!=896 or not torch.isfinite(v).all() or v.shape[1]>frames or v.shape[1]<4:drops["bad_shape"]+=1;continue
   priority=hashlib.sha256(("490026:"+i).encode()).hexdigest()
   r=(priority,i,v[0].clone(),frames,p.name)
   ls=pools[s];ls.append(r);ls.sort(key=lambda z:z[0])
   if len(ls)>8:ls.pop()
  if n%8==0:print("SCAN",n+1,len(paths),"fit_speakers",len(pools),"seen",len(seen),flush=True)
  del rows
 people=sorted(pools);assert len(people)>=120
 # balanced round robin fixed 512, same examples for A/B
 selected=[]
 for j in range(8):
  order=people.copy();random.Random(490026+j).shuffle(order)
  selected.extend((s,*pools[s][j]) for s in order if j<len(pools[s]))
 chosen=selected[:512];assert len(chosen)==512
 # codebook fitting ONLY these 512 fit clips; evenly sample max16 positions per clip
 samples=torch.cat([x[3][torch.linspace(0,x[3].shape[0]-1,min(16,x[3].shape[0])).long()].float() for x in chosen])
 center=samples.mean(0);samples=torch.nn.functional.normalize(samples-center,dim=-1)
 gen=torch.Generator().manual_seed(490026);c=samples[torch.randperm(len(samples),generator=gen)[:64]].clone()
 for ep in range(20):
  ass=(samples@c.T).argmax(1);n=torch.bincount(ass,minlength=64);new=torch.zeros_like(c).index_add_(0,ass,samples)
  c=torch.where(n[:,None]>0,torch.nn.functional.normalize(new,dim=-1),c)
  if ep%5==0:print("KMEANS",ep,"populated",int((n>0).sum()),flush=True)
 allrows=[];hist=collections.Counter()
 for s,priority,i,v,frames,shard in chosen:
  units=(torch.nn.functional.normalize(v.float()-center,dim=-1)@c.T).argmax(1).unique_consecutive().add(1).tolist()
  if len(units)<2 or len(units)>frames:drops["ctc_infeasible"]+=1;continue
  hist.update(units);allrows.append(dict(id=i,speaker=s,units=units,frames=frames,audio_steps=len(v),shard=shard,text_sha=hashlib.sha256(texts[i].encode()).hexdigest()))
 assert len(allrows)>=461 and len(hist)>=48
 manifest={"source_sha":sha(sp),"meta_sha":sha(met),"fit_only":True,"seed":490026,"rows":allrows}
 out=a.run/"unit-labels.json";out.write_text(json.dumps(manifest,ensure_ascii=False));save_checkpoint({"center":center,"codebook":c,"manifest_sha":sha(out)},a.run/"codebook.pt")
 summary=dict(state="verified_preflight",source_shards=len(paths),fit_seen=len(seen),presampled=len(chosen),labels=len(allrows),speakers=len({r["speaker"] for r in allrows}),unit_types=len(hist),median_units=statistics.median(len(r["units"]) for r in allrows),median_audio_steps=statistics.median(r["audio_steps"] for r in allrows),max_unit_fraction=max(hist.values())/sum(hist.values()),drops=dict(drops),manifest_sha=sha(out),codebook_sha=sha(a.run/"codebook.pt"))
 (a.run/"preflight-summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
