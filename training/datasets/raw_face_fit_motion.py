"""Fit-only paired raw recrop and causal, head-normalized lower-face motion.
No camera, audio, identity inference, text-based alignment or model fitting.
"""
import argparse,hashlib,json,os,pathlib,tempfile,zipfile
from training.evaluation.raw_face_crop_parity import (cv2,mp,np,crop,MODELS,guard,decode,digest,atomic_json,extract_member)
# Jaw and cheek contour points; avoid lip points already represented by mouth crop.
LANDMARKS=(152,175,199,200,172,397,136,365,150,379,149,378,234,454,93,323)
FPS=25
class TrackingProxy:
    def __init__(self,tracker):self.tracker=tracker;self.result=None
    def process(self,image):
        self.result=self.tracker.process(image);return self.result

def motion_coords(result,size):
    points=result.multi_face_landmarks[0].landmark
    arr=np.asarray([[points[j].x,points[j].y] for j in (33,263,*LANDMARKS)],dtype=np.float32)*np.asarray(size,dtype=np.float32)
    a,b=arr[:2];d=b-a;scale=float(np.linalg.norm(d))
    if scale<16 or not np.isfinite(arr).all():return None
    u=d/scale;v=np.asarray([-u[1],u[0]],dtype=np.float32)
    return ((arr[2:]-(a+b)*.5) @ np.stack([u,v],axis=1)/scale).reshape(-1)

def raw_decode(path,template,run):
    cap=cv2.VideoCapture(str(path));assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.01
    frames=[];motion=[];valid=[];mvalid=[];times=[];ticks=[];i=tick=0;base=prev=None
    try:
        with mp.solutions.face_mesh.FaceMesh(max_num_faces=2,refine_landmarks=False) as tracker:
            proxy=TrackingProxy(tracker)
            while True:
                ok,frame=cap.read()
                if not ok:break
                stamp=i/30;i+=1
                if i%120==0:guard(run)
                if stamp+1e-6<tick/FPS:continue
                obs=crop(frame,proxy,template);good=obs is not None
                patch=obs[0] if good else np.zeros((88,88),np.uint8)
                coords=motion_coords(proxy.result,frame.shape[1::-1]) if good else None
                mgood=coords is not None
                if mgood:
                    if base is None:base=coords.copy()
                    disp=coords-base
                    vel=coords-prev if prev is not None else np.zeros_like(coords)
                    feat=np.concatenate([disp,vel]).astype(np.float32);prev=coords.copy()
                else:feat=np.zeros(len(LANDMARKS)*4,np.float32);prev=None
                frames.append(patch.copy());motion.append(feat);valid.append(good);mvalid.append(mgood);times.append(stamp);ticks.append(tick/FPS);tick+=1
    finally:cap.release()
    assert frames
    return dict(raw=np.stack(frames),motion=np.stack(motion),raw_valid=np.asarray(valid,bool),motion_valid=np.asarray(mvalid,bool),raw_times=np.asarray(times),raw_ticks=np.asarray(ticks),raw_source_frames=i)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    run=a.run;run.mkdir(parents=True,exist_ok=True);guard(run,True);cv2.setNumThreads(2)
    pool=a.data/"raw-face-20261225/range-fit-20261225";mf=pool/"manifest.json";m=json.loads(mf.read_text());mh=digest(mf);assert mh=="5681205005f88431d011ec7041bfd2f7e3335f866414d631a1a491e672efde3b"
    ver=json.loads((pool/"verified-summary.json").read_text());assert ver["state"]=="verified" and ver["manifest_sha256"]==mh and ver["no_dev_locked_val_overlap"]
    sp=a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";assert digest(sp)==m["source_manifest"]
    split=json.loads(sp.read_text())["split_speakers"];rows=m["samples"];assert len(rows)==117 and len({x["speaker"] for x in rows})==16 and {x["speaker"] for x in rows}<=set(split["fit"]) and not {x["speaker"] for x in rows}&(set(split["dev"])|set(split["locked"]))
    template=np.load(MODELS/"cnv/preparation/20words_mean_face.npy")[[28,33,36,39,42,45,48,54]]
    conf=dict(source_manifest_sha=mh,split_sha=digest(sp),landmarks=list(LANDMARKS),fps=25,features="relative_eye_axis_first_valid_displacement_and_consecutive_velocity")
    state=dict(config=conf,state="running",samples=[])
    summary=run/"summary.json"
    if summary.exists():
        state=json.loads(summary.read_text());assert state["config"]==conf
        for x in state["samples"]:assert digest(run/(x["id"]+".npz"))==x["npz_sha256"]
    done={x["id"] for x in state["samples"]}
    with zipfile.ZipFile(a.data/"processed_train.zip") as z:
        for r in rows:
            i=r["id"]
            if i in done:continue
            guard(run);path=pool/"face"/(i+".mp4");assert digest(path)==r["sha256"]
            raw=raw_decode(path,template,run)
            with tempfile.TemporaryDirectory(dir=run) as td:
                p=pathlib.Path(td)/"mouth.mp4";extract_member(z,f"processed_train/{i}.mp4",p);official=decode(p,False,template,run)
            n=len(raw["raw"]);o=len(official["frames"]);assert raw["motion"].shape==(n,len(LANDMARKS)*4) and np.isfinite(raw["motion"]).all()
            assert np.all(raw["motion"][~raw["motion_valid"]]==0) and np.all(raw["raw"][~raw["raw_valid"]]==0)
            dst=run/(i+".npz");tmp=run/(i+".part.npz")
            np.savez_compressed(tmp,**raw,official=official["frames"],official_ticks=official["target_times"])
            tmp.replace(dst);row=dict(id=i,speaker=r["speaker"],source_sha=r["sha256"],text_sha=r["text_sha"],npz_sha256=digest(dst),raw_frames=n,official_frames=o,raw_valid=int(raw["raw_valid"].sum()),motion_valid=int(raw["motion_valid"].sum()),duration_delta_s=raw["raw_source_frames"]/30-official["raw_frame_count"]/25)
            state["samples"].append(row);atomic_json(summary,state);print("FIT",len(state["samples"]),i,row["raw_valid"],row["motion_valid"],n,flush=True)
    assert len(state["samples"])==117;state["state"]="complete";atomic_json(summary,state);print("COMPLETE",flush=True)
if __name__=="__main__":main()
