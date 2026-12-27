"""Exp52 paired official/affine-runtime mouth crops for verified fit-only raw face pool."""
import argparse,json,os,pathlib,tempfile,zipfile
from training.evaluation.raw_face_crop_parity import (cv2,np,MODELS,guard,decode,digest,atomic_json,extract_member)
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True);cv2.setNumThreads(2)
 r=a.run;pool=r.parent/"range-scale-20261226";mf=pool/"combined-fit-manifest.json";m=json.loads(mf.read_text());v=json.loads((pool/"verified-summary.json").read_text());assert v["state"]=="verified" and v["combined_manifest_sha"]==digest(mf)
 sp=a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";assert digest(sp)==v["source_manifest_sha"];split=json.loads(sp.read_text())["split_speakers"];fit=set(split["fit"])
 rows=m["rows"];assert len(rows)==v["clips"] and len({x["id"] for x in rows})==len(rows) and {x["speaker"] for x in rows}<=fit
 template=np.load(MODELS/"cnv/preparation/20words_mean_face.npy")[[28,33,36,39,42,45,48,54]]
 cfg=dict(source_manifest_sha=digest(mf),split_sha=digest(sp),fps=25,transform="Exp39 affine runtime crop, causal sample with explicit missing mask")
 summary=r/"summary.json"
 state=json.loads(summary.read_text()) if summary.exists() else dict(config=cfg,state="running",samples=[])
 assert state["config"]==cfg;done={x["id"] for x in state["samples"]}
 for x in state["samples"]:assert digest(r/(x["id"]+".npz"))==x["npz_sha256"]
 with zipfile.ZipFile(a.data/"processed_train.zip") as z:
  for x in rows:
   i=x["id"]
   if i in done:continue
   guard(r);src=r.parent/x["pool"]/"face"/(i+".mp4");assert digest(src)==x["sha256"]
   raw=decode(src,True,template,r)
   with tempfile.TemporaryDirectory(dir=r) as td:
    p=pathlib.Path(td)/"official.mp4";extract_member(z,f"processed_train/{i}.mp4",p);old=decode(p,False,template,r)
   rf,of=raw["frames"],old["frames"];n,q=len(rf),len(of)
   assert rf.shape==(n,88,88) and of.shape==(q,88,88);assert np.all(rf[~raw["valid"]]==0)
   dst=r/(i+".npz");tmp=r/(i+".part.npz")
   np.savez_compressed(tmp,raw=rf,official=of,raw_valid=raw["valid"],raw_times=raw["src_times"],raw_ticks=raw["target_times"],official_ticks=old["target_times"])
   tmp.replace(dst)
   state["samples"].append(dict(id=i,speaker=x["speaker"],source_sha=x["sha256"],text_sha=x["text_sha"],npz_sha256=digest(dst),raw_frames=n,official_frames=q,raw_valid=int(raw["valid"].sum()),duration_delta_s=raw["raw_frame_count"]/30-old["raw_frame_count"]/25))
   atomic_json(summary,state); print("PAIR",len(state["samples"]),i,int(raw["valid"].sum()),n,flush=True)
 assert len(state["samples"])==len(rows);state["state"]="complete";atomic_json(summary,state);print("COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
