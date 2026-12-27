"""Independently verify both fit-only raw-face pools and preregister combined sample manifest."""
import argparse,collections,csv,hashlib,json,pathlib,subprocess,zipfile,zlib,os
from training.datasets.select_raw_face_train_ranges import guard,REV,META,SPLIT
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
 face=a.run.parent;roots=[face/"range-fit-20261225",a.run]
 sp=a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";mt=a.data/"meta_train.csv";assert sha(sp)==SPLIT and sha(mt)==META
 split=json.loads(sp.read_text())["split_speakers"];fit=set(split["fit"]);assert len(fit)==145 and not fit&set(split["dev"]+split["locked"])
 with mt.open(encoding="utf-8-sig",newline="") as f:meta={x["ID"]:hashlib.sha256(x["TEXT"].encode()).hexdigest() for x in csv.DictReader(f) if x["ID"].split("_")[0] in fit}
 with zipfile.ZipFile(a.data/"processed_train.zip") as z:processed={pathlib.PurePosixPath(v).stem for v in z.namelist() if v.startswith("processed_train/") and v.endswith(".mp4")}
 allrows=[];ids=set();counts=collections.Counter();shas={}
 for root in roots:
  mfile=root/"manifest.json";m=json.loads(mfile.read_text());shas[root.name]=sha(mfile);assert m["revision"]==REV and m["source_manifest"]==SPLIT and m["metadata_sha"]==META
  assert {x["id"] for x in m["samples"]}=={x.stem for x in (root/"face").glob("*.mp4")}
  for j,x in enumerate(m["samples"]):
   if j%16==0:guard(a.run)
   i=x["id"];s=x["speaker"];assert i not in ids and s in fit and i.split("_")[0]==s and i in meta and i in processed and x["text_sha"]==meta[i]
   path=root/"face"/(i+".mp4");raw=path.read_bytes();assert len(raw)==x["bytes"] and hashlib.sha256(raw).hexdigest()==x["sha256"] and f"{zlib.crc32(raw)&0xffffffff:08x}"==x["crc32"]
   v=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate,nb_frames,duration","-of","json",str(path)],timeout=15))["streams"];assert len(v)==1 and v[0]==x["video"]
   allrows.append(dict(**x,pool=root.name));counts[s]+=1;ids.add(i)
  print("VERIFIED POOL",root.name,len(m["samples"]),flush=True)
 s=json.loads((a.run/"status.json").read_text());assert s["state"]=="complete";assert s["checked"]<=512 and s["network_budget_bytes"]<=4*2**30
 o=dict(state="verified",source_manifest_sha=SPLIT,metadata_sha=META,pool_shas=shas,clips=len(allrows),new_clips=len(allrows)-117,speakers=len(counts),counts=dict(counts),retained_bytes=sum(x["bytes"] for x in allrows),network_budget_bytes=s["network_budget_bytes"],no_dev_locked_val_overlap=True)
 (a.run/"combined-fit-manifest.json").write_text(json.dumps(dict(config=o,rows=allrows),indent=2));o["combined_manifest_sha"]=sha(a.run/"combined-fit-manifest.json");(a.run/"verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
if __name__=="__main__":main()
