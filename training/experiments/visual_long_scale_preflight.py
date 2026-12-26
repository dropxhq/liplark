"""Exp50 pre-register fresh fit-only visual clips for longer training, no new data acquisition."""
import argparse,collections,csv,hashlib,json,os,pathlib,random,tempfile,zipfile
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
 import cv2
 cv2.setNumThreads(1)
 root=a.data/"qwen-asr-vision";sp=root/"speaker-invariant-20261225/manifest.json";source=root/"visual-scale-4096-20261225";prior=json.loads((source/"manifest.json").read_text());split=json.loads(sp.read_text())["split_speakers"]
 assert sha(sp)=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85" and sha(source/"B-visual-final.pt")=="f0b0ddaa4eff060b975121ad51b90867cc9f2933f9d864bfdb8332ecc4e0a734"
 fit=set(split["fit"]);exclude={r["id"] for k in ("fit_old","fit_new","fit_still","dev","dev_still") for r in prior[k]}
 assert len(fit)==145
 met=a.data/"meta_train.csv";assert sha(met)==prior["meta_sha"]
 chars=set(s.split()[0] for s in (a.data/"cnvsrc2025-source/VSR/datamodule/char_units.txt").read_text().splitlines() if s.strip())
 pools=collections.defaultdict(list)
 with met.open(encoding="utf-8-sig",newline="") as f:
  for v in csv.DictReader(f):
   i=v["ID"];s=i.split("_")[0];t=normalize(v["TEXT"])
   if s in fit and i not in exclude and 4<=len(t)<=100:
    pools[s].append((i,t))
 for s,rows in pools.items():rows.sort(key=lambda r:hashlib.sha256(("500026:"+r[0]).encode()).hexdigest())
 people=sorted(pools);assert len(people)==145
 candidates=[]
 for k in range(max(map(len,pools.values()))):
  order=people.copy();random.Random(500026+k).shuffle(order)
  candidates.extend((s,*pools[s][k]) for s in order if k<len(pools[s]))
 selected=[];reject=collections.Counter()
 zpath=a.data/"processed_train.zip";zs=zpath.stat()
 with tempfile.TemporaryDirectory(dir=a.run) as tmp,zipfile.ZipFile(zpath) as z:
  vfile=pathlib.Path(tmp)/"v.mp4"
  for idx,(s,i,t) in enumerate(candidates):
   if len(selected)>=4096:break
   if idx%64==0:guard(a.run)
   try:info=z.getinfo(f"processed_train/{i}.mp4");raw=z.read(info)
   except KeyError:reject["missing"]+=1;continue
   vfile.write_bytes(raw);cap=cv2.VideoCapture(str(vfile))
   try: frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
   finally:cap.release()
   labels=[c if c in chars else "<unk>" for c in t]
   if not (24.5<=fps<=25.5 and w==h==96 and frames<=750 and frames>=len(labels)+sum(a==b for a,b in zip(labels,labels[1:]))):reject["format_or_ctc"]+=1;continue
   selected.append(dict(id=i,speaker=s,chars=len(t),frames=frames,text_sha=hashlib.sha256(t.encode()).hexdigest(),video_sha=hashlib.sha256(raw).hexdigest(),video_crc=info.CRC,video_bytes=len(raw)))
   if len(selected)%256==0:print("PREP",len(selected),"rejected",dict(reject),flush=True)
 assert len(selected)==4096 and len({x["speaker"] for x in selected})==145
 m=dict(fit=selected,still=prior["fit_still"],dev=prior["dev"],devstill=prior["dev_still"],source_sha=sha(source/"manifest.json"),start_sha=sha(source/"B-visual-final.pt"),split_sha=sha(sp),meta_sha=sha(met),zip_mtime_ns=zs.st_mtime_ns,zip_size=zs.st_size,seed=500026,rejected=dict(reject))
 assert len({x["id"] for k in ("fit","still","dev","devstill") for x in m[k]})==4460
 assert not set(x["id"] for x in selected)&exclude
 p=a.run/"manifest.json";p.write_text(json.dumps(m,ensure_ascii=False));print("PREP COMPLETE",sha(p),dict(reject),flush=True)
if __name__=="__main__":main()
