"""Exp53: aligned complementary lower-face pixels, fixed mouth occlusion, same 25Hz grid."""
import argparse,json,os,pathlib,tempfile,zipfile
from training.evaluation.raw_face_crop_parity import cv2,mp,np,MODELS,guard,digest,atomic_json,extract_member

# Canonical 150x150 region around nose, cheeks, jaw on 68-point mean face.
# Constant mask: no changing mask shape leaks lip movement.
MASK=(20,32,76,72) # x0,y0,x1,y1; all lip landmarks must remain inside
LIPS=(61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,13,14)
def decode(path,template,run):
    cap=cv2.VideoCapture(str(path));assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.01
    frames=[];valid=[];times=[];i=tick=0
    mx0,my0,mx1,my1=MASK
    try:
        with mp.solutions.face_mesh.FaceMesh(max_num_faces=2,refine_landmarks=False) as tracker:
            while True:
                ok,frame=cap.read()
                if not ok:break
                t=i/30;i+=1
                if i%120==0:guard(run)
                if t+1e-6<tick/25:continue
                tick+=1;times.append(t);patch=np.zeros((96,96),np.uint8);good=False
                res=tracker.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                if res.multi_face_landmarks and len(res.multi_face_landmarks)==1:
                    points=res.multi_face_landmarks[0].landmark;size=np.array(frame.shape[1::-1])
                    # Stable eyes/nasal bridge only; do not stabilize by lips or jaw.
                    obs=np.float32([[points[k].x,points[k].y] for k in (6,2,33,133,362,263)])*size
                    mat,_=cv2.estimateAffinePartial2D(obs,template,method=cv2.LMEDS)
                    if mat is not None and np.linalg.norm(obs[2]-obs[5])>=16:
                        mat[:,2]-=np.array([55.,81.]);mat*=96/150
                        lip=(np.array([[points[k].x,points[k].y] for k in LIPS])*size)@mat[:,:2].T+mat[:,2]
                        good=bool(np.all(lip[:,0]>=mx0+2)&np.all(lip[:,0]<mx1-2)&np.all(lip[:,1]>=my0+2)&np.all(lip[:,1]<my1-2))
                        if good:
                            patch=cv2.warpAffine(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),mat,(96,96));patch[my0:my1,mx0:mx1]=0
                frames.append(patch);valid.append(good)
    finally:cap.release()
    assert frames
    return np.stack(frames),np.asarray(valid,dtype=bool),np.asarray(times)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True);cv2.setNumThreads(2)
    r=a.run;parent=r.parent;fit=parent/"range-scale-20261226/combined-fit-manifest.json";v=json.loads((fit.parent/"verified-summary.json").read_text());assert digest(fit)==v["combined_manifest_sha"]=="1ffab30888dce2277bda3a77e2e4f63f32579adebd816a8fa2c29eaf7ce04f73"
    recrop=parent/"scale-fit-recrops-20261226";eligible=recrop/"eligible-fit-manifest.json";assert digest(eligible)=="fa0ade37156d23b22aa9a035c07f49454e42459bf8016780ff32d632f103fffa"
    ctc=parent/"scale-recrop-ctc-20261226/manifest.json";assert digest(ctc)=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f"
    cm=json.loads(ctc.read_text());sources={x["id"]:x for x in json.loads(fit.read_text())["rows"]};train={x["id"]:x for x in json.loads(eligible.read_text())["rows"]};assert set(train)==set(sources)
    val=parent/"crop-parity-fixed647-20261225";members=json.loads((parent/"face-val-manifest.json").read_text())["members"]
    rows=[dict(id=i,split="fit",speaker=x["speaker"],raw_sha=sources[i]["sha256"],mouth_sha=x["npz_sha256"]) for i,x in train.items()]
    drows={x["id"]:x for x in cm["dev"]};rows.extend(dict(id=i,split="dev",speaker=x["speaker"],mouth_sha=x["npz_sha"],member=members[i]) for i,x in drows.items())
    assert len(rows)==len({x["id"] for x in rows}) and not {x["speaker"] for x in rows if x["split"]=="fit"}&{x["speaker"] for x in rows if x["split"]=="dev"}
    cfg=dict(fit_sha=digest(fit),eligible_sha=digest(eligible),ctc_sha=digest(ctc),face_val_manifest_sha=digest(parent/"face-val-manifest.json"),mask=list(MASK),fps=25,geometry="stable six eye/nose affine, canonical x55 y81 150px square to 96; fixed mouth mask; all lips inside margin")
    summary=r/"summary.json";state=json.loads(summary.read_text()) if summary.exists() else dict(config=cfg,state="running",samples=[])
    assert state["config"]==cfg;done={x["id"] for x in state["samples"]}
    for x in state["samples"]:assert digest(r/(x["id"]+".npz"))==x["pixel_sha"]
    template=np.load(MODELS/"cnv/preparation/20words_mean_face.npy")[[28,33,36,39,42,45]]
    with zipfile.ZipFile(parent/"val.zip") as z:
        for x in rows:
            i=x["id"]
            if i in done:continue
            guard(r);mouth=(recrop if x["split"]=="fit" else val)/(i+".npz");assert digest(mouth)==x["mouth_sha"]
            with np.load(mouth,allow_pickle=False) as m:raw_times=m["raw_times"];raw_valid=m["raw_valid"]
            if x["split"]=="fit":
                src=parent/sources[i]["pool"]/"face"/(i+".mp4");assert digest(src)==x["raw_sha"];arr,valid,times=decode(src,template,r)
            else:
                with tempfile.TemporaryDirectory(dir=r) as td:
                    src=pathlib.Path(td)/"face.mp4";extract_member(z,x["member"],src);arr,valid,times=decode(src,template,r)
            assert len(arr)==len(raw_times) and np.allclose(times,raw_times), (i,len(arr),len(raw_times))
            valid &= raw_valid;arr[~valid]=0
            assert np.all(arr[:,MASK[1]:MASK[3],MASK[0]:MASK[2]]==0)
            dst=r/(i+".npz");tmp=r/(i+".part.npz");np.savez_compressed(tmp,pixels=arr,valid=valid,times=times);tmp.replace(dst)
            state["samples"].append(dict(**x,frames=len(arr),valid=int(valid.sum()),pixel_sha=digest(dst)));atomic_json(summary,state)
            print("PIXEL",len(state["samples"]),len(rows),x["split"],i,int(valid.sum()),len(arr),flush=True)
    state["state"]="complete";atomic_json(summary,state);print("COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
