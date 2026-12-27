"""Fit-only paired 25Hz actual-timestamp mouth recrop preflight, Linux CPU only."""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
import zipfile
import zlib

from training.datasets.index_chineselips_raw_train import SplitReader
from training.datasets.download_chineselips_raw_train import SIZE,REV,DIGESTS
from training.datasets.select_raw_face_train_ranges import sha,atomic
from runtime.vision import crop,template
from training.evaluation.cer import normalize

import numpy as np
import cv2
import mediapipe as mp

def load(p):return json.loads(p.read_text())

def guard(r):
    mem={k:int(vals.split()[0]) for line in pathlib.Path("/proc/meminfo").read_text().splitlines() if ":" in line for k,vals in [line.split(":",1)]}
    assert mem["MemAvailable"]/mem["MemTotal"]>=.30
    assert mem["SwapTotal"]-mem["SwapFree"]<=256*1024
    assert shutil.disk_usage(r).free>30*2**30

def pts(file,expected):
    o=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate,duration,nb_frames:frame=best_effort_timestamp_time","-show_frames","-of","json",str(file)],timeout=30))
    s=o["streams"][0]
    t=np.array([float(x["best_effort_timestamp_time"]) for x in o["frames"] if "best_effort_timestamp_time" in x],dtype=np.float64)
    assert len(t)>0 and np.all(np.diff(t)>0) and abs(t[0])<1e-6
    # Raw public FACE clips can have either 25 or 30 fps. Keep actual PTS
    # sampling identical; verify regular cadence instead of assuming 30.
    allowed={"25/1","30/1"} if expected==30 else {"25/1"}
    assert s["r_frame_rate"] in allowed, (str(file),s["r_frame_rate"])
    rate=int(s["r_frame_rate"].split("/")[0])
    assert np.allclose(np.diff(t),1/rate,atol=1.1e-6,rtol=0), (str(file),rate)
    assert (s["width"],s["height"])==((1280,720) if expected==30 else (96,96))
    return t,rate

def decode_selected(p,indices,raw,reference,run):
    cap=cv2.VideoCapture(str(p))
    assert cap.isOpened()
    out=[];mask=[];j=0;count=0
    tracker=mp.solutions.face_mesh.FaceMesh(max_num_faces=2,refine_landmarks=False) if raw else None
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if count%120==0:guard(run)
            while j<len(indices) and count==indices[j]:
                if raw:
                    obs=crop(frame,tracker,reference)
                    good=obs is not None
                    patch=obs[0] if good else np.zeros((88,88),dtype=np.uint8)
                else:
                    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                    assert gray.shape==(96,96)
                    patch=gray[4:92,4:92]
                    good=True
                out.append(patch.copy())
                mask.append(good)
                j+=1
            count+=1
    finally:
        cap.release()
        if tracker:tracker.close()
    assert j==len(indices) and len(out)==len(indices)
    return np.stack(out),np.asarray(mask,dtype=bool),count

def longest_gap(mask):
    m=c=0
    for x in mask:
        c=0 if x else c+1;m=max(m,c)
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    p.add_argument("--selection",type=pathlib.Path)
    p.add_argument("--limit",type=int,default=512)
    a=p.parse_args()
    os.umask(0o077)
    assert os.uname().sysname=="Linux" and os.getpriority(os.PRIO_PROCESS,0)>=15
    cv2.setNumThreads(2)
    d,r=a.data,a.run;r.mkdir(exist_ok=True,parents=True)
    guard(r)
    rawdir=d/"raw-train-20261227"
    m=load(rawdir/"fit-face-local-index.json")
    audit=load(rawdir/"exp64-crop-provenance-audit.json")
    idx={x["id"]:x for x in m["samples"]}
    assert m["revision"]==REV and len(idx)==len(m["samples"])
    selection=None
    if a.selection:
        selection=load(a.selection)
        assert selection["state"]=="selected_before_recrop" and selection["index_sha"]==sha(rawdir/"fit-face-local-index.json")
        assert selection["quality_policy"]==dict(min_valid_fraction=.95,max_missing_run=5)
        assert 1<=a.limit<=len(selection["rows"])==7680
        chosen=[x["id"] for x in selection["rows"][:a.limit]]
        sel_rows={x["id"]:x for x in selection["rows"]}
        selection_sha=sha(a.selection)
        met=d/"meta_train.csv";assert selection["metadata_sha"]==sha(met)
        with met.open(encoding="utf-8-sig") as f:
            labels={x["ID"]:x["TEXT"] for x in csv.DictReader(f)}
        assert all(sel_rows[i]["raw_text_sha"]==idx[i]["text_sha"]==hashlib.sha256(labels[i].encode()).hexdigest()
                   and sel_rows[i]["text_sha"]==hashlib.sha256(normalize(labels[i]).encode()).hexdigest() for i in chosen)
    else:
        chosen=[x["id"] for x in audit["samples"]]
        sel_rows={}
        selection_sha=None
    fit=set(load(d/"qwen-asr-vision/speaker-invariant-20261225/manifest.json")["split_speakers"]["fit"])
    vols=m["verified_volumes"]
    assert all(x==dict(name=f"train.z{i+1:02d}",size=SIZE,sha256=DIGESTS[i]) for i,x in enumerate(vols))
    reader=SplitReader([rawdir/x["name"] for x in vols],SIZE)
    reference=template()
    summary_path=r/("summary.json" if selection else "pilot-summary.json")
    rows=[]
    if selection and summary_path.exists():
        prior=load(summary_path)
        assert prior["selection_sha"]==selection_sha
        rows=prior["samples"]
        assert [x["id"] for x in rows]==chosen[:len(rows)]
        assert all(sha(r/(x["id"]+".npz"))==x["npz_sha"] for x in rows)
    started=time.monotonic()
    prior_count=len(rows)
    sheets=[]
    try:
        with zipfile.ZipFile(d/"processed_train.zip") as z:
            for i in chosen[len(rows):]:
                entry=idx[i]
                assert entry["speaker"] in fit
                data=reader.read(entry["payload_offset"],entry["compressed_bytes"])
                raw=data if entry["method"]==0 else zlib.decompress(data,-15)
                assert len(raw)==entry["bytes"] and zlib.crc32(raw)&0xffffffff==int(entry["crc32"],16)
                official=z.read(f"processed_train/{i}.mp4")
                if selection:
                    assert hashlib.sha256(official).hexdigest()==sel_rows[i]["official_sha"] and entry["text_sha"]==sel_rows[i]["raw_text_sha"]
                with tempfile.TemporaryDirectory(dir=r) as tmp:
                    td=pathlib.Path(tmp)
                    rp=td/"raw.mp4";op=td/"official.mp4"
                    rp.write_bytes(raw);op.write_bytes(official)
                    (rt,raw_rate),(ot,official_rate)=pts(rp,30),pts(op,25)
                    # Use common observed time support, not transcript length.
                    ticks=np.arange(int(np.floor((min(rt[-1],ot[-1])+1e-6)*25))+1,dtype=np.float64)/25
                    ri=np.searchsorted(rt,ticks-1e-6)
                    oi=np.searchsorted(ot,ticks-1e-6)
                    assert np.all(ri<len(rt)) and np.all(oi<len(ot))
                    assert np.all(rt[ri]-ticks>=-1e-6) and np.all(rt[ri]-ticks<1/raw_rate+1e-6)
                    assert np.max(np.abs(ot[oi]-ticks))<1e-6
                    face,valid,rc=decode_selected(rp,ri,True,reference,r)
                    mouth,om,oc=decode_selected(op,oi,False,reference,r)
                    assert rc==len(rt) and oc==len(ot) and om.all()
                assert face.shape==mouth.shape==(len(ticks),88,88) and np.all(face[~valid]==0)
                output=r/(i+".npz");tmp=r/(i+".tmp.npz")
                np.savez_compressed(tmp,raw=face,official=mouth,raw_valid=valid,raw_times=rt[ri],official_times=ot[oi],ticks=ticks)
                tmp.replace(output)
                g=longest_gap(valid)
                row=dict(id=i,speaker=entry["speaker"],text_sha=sel_rows[i]["text_sha"] if selection else entry["text_sha"],raw_text_sha=entry["text_sha"],raw_sha=hashlib.sha256(raw).hexdigest(),official_sha=hashlib.sha256(official).hexdigest(),paired_frames=len(ticks),raw_frame_rate=raw_rate,official_frame_rate=official_rate,raw_source_frames=rc,official_source_frames=oc,raw_valid=int(valid.sum()),valid_fraction=float(valid.mean()),max_missing_run=g,eligible=bool(valid.mean()>=.95 and g<=5),npz_sha=sha(output))
                rows.append(row)
                # Mouth only contact sheet, no identity inference or raw face retention.
                ks=[0,len(ticks)//2,len(ticks)-1]
                top=np.concatenate([mouth[k] for k in ks],axis=1)
                bottom=np.concatenate([face[k] for k in ks],axis=1)
                sheet=np.concatenate([top,bottom],axis=0)
                caption=np.zeros((24,264),np.uint8)
                cv2.putText(caption,f"{i[:3]}  valid {valid.mean():.0%}",(2,18),cv2.FONT_HERSHEY_SIMPLEX,.45,255,1)
                if not selection or len(rows)<=12:sheets.extend([caption,sheet,np.zeros((6,264),np.uint8)])
                atomic(summary_path,dict(state="running",selection_sha=selection_sha,samples=rows,requested_pairs=len(chosen),eligible=sum(x["eligible"] for x in rows),last_update=time.time()))
                print("PAIR",i,len(ticks),int(valid.sum()),g,flush=True)
        assert len(rows)==len(chosen)
        if sheets:cv2.imwrite(str(r/"mouth-only-contact-sheet.png"),np.concatenate(sheets,axis=0))
        atomic(summary_path,dict(state="complete",selection_sha=selection_sha,samples=rows,requested_pairs=len(chosen),eligible=sum(x["eligible"] for x in rows),last_run_pairs=len(rows)-prior_count,last_run_seconds=time.monotonic()-started,mask_policy="common 25Hz PTS support; first source frame >= target tick; explicit tracking mask; >=95% valid and <=5 consecutive missing"))
    finally:reader.close()

if __name__=="__main__":main()
