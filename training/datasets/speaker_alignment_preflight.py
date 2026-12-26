"""Experiment 31, local training-only forced alignment preflight; no network."""
import argparse, collections, csv, hashlib, io, json, math, os, pathlib, subprocess, sys, tempfile, time, wave, zipfile
from training.datasets.alignment_labels import frame_labels
from training.evaluation.cer import normalize
from training.experiments.paired_visual_ctc import resource_snapshot, evaluate_guard

MANIFEST="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
REVISION="c07281df297b9905d24a508279258cccf987a064"
def file_sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n");tmp.replace(path)
def guard(run):
    return evaluate_guard(resource_snapshot(run),None)
def worker(data,run):
    guard(run)
    assert file_sha(run/"manifest.json")==MANIFEST
    m=json.loads((run/"manifest.json").read_text())
    verify=json.loads((run/"aligner-verified.json").read_text())
    assert verify["revision"]==REVISION
    assert file_sha(run/"aligner-model/model.safetensors")==verify["files"]["model.safetensors"]["hash"]
    for name,h in m["metadata_sha"].items(): assert file_sha(data/name)==h
    fit={x["id"]:x for x in m["sets"]["fit_real"]}
    ids=m["alignment_preflight"]
    assert len(ids)==len(set(ids))==64 and set(ids)<=fit.keys()
    assert len({fit[i]["speaker"] for i in ids})==64
    with (data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:
        texts={r["ID"]:r["TEXT"] for r in csv.DictReader(f) if r["ID"] in set(ids)}
    assert set(texts)==set(ids)
    for i,t in texts.items():assert hashlib.sha256(normalize(t).encode()).hexdigest()==fit[i]["text_sha"]
    sys.path.append(str(data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    import torch, cv2, numpy as np
    from transformers import AutoProcessor,AutoModelForTokenClassification
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    assert torch.backends.mps.is_available() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]=="0"
    p=AutoProcessor.from_pretrained(run/"aligner-model",local_files_only=True)
    model=AutoModelForTokenClassification.from_pretrained(run/"aligner-model",local_files_only=True,dtype=torch.bfloat16,attn_implementation="eager").eval().to("mps")
    assert all(t.device.type=="mps" for t in model.parameters())
    guard(run); print("MPS aligner loaded",flush=True)
    results=run/"alignment-preflight";results.mkdir(exist_ok=True)
    with zipfile.ZipFile(data/"processed_train.zip") as z, tempfile.TemporaryDirectory(dir=run) as tmp:
        for i in ids:
            guard(run)
            fn=results/(i+".json")
            if fn.exists():
                old=json.loads(fn.read_text());assert old["manifest_sha"]==MANIFEST and old["revision"]==REVISION and old["id"]==i;continue
            started=time.monotonic()
            with wave.open(io.BytesIO(z.read(f"processed_train/{i}.wav"))) as w:
                assert w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000
                samples=w.getnframes(); audio=np.frombuffer(w.readframes(samples),dtype="<i2").astype(np.float32)/32768
            assert len(audio)==samples
            v=pathlib.Path(tmp)/"video.mp4";v.write_bytes(z.read(f"processed_train/{i}.mp4"))
            cap=cv2.VideoCapture(str(v));assert cap.isOpened()
            fps=float(cap.get(cv2.CAP_PROP_FPS));reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); count=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                assert frame.shape[:2]==(96,96);count+=1
            cap.release();v.unlink()
            assert abs(fps-25)<.01 and count>0
            inputs,words=p.prepare_forced_aligner_inputs(audio=audio,transcript=texts[i],language="Chinese",return_tensors="pt")
            inputs=inputs.to(model.device,model.dtype)
            with torch.inference_mode():
                output=model(**inputs)
            assert output.logits.device.type=="mps" and torch.isfinite(output.logits).all().item()
            tok=model.config.timestamp_token_id
            raw=(output.logits.argmax(-1)[0][inputs["input_ids"][0]==tok].float()*p.timestamp_segment_time/1000).cpu().tolist()
            items=p.decode_forced_alignment(logits=output.logits,input_ids=inputs["input_ids"],word_lists=words,timestamp_token_id=tok)[0]
            assert len(raw)==2*len(items)
            # Preserve raw predictions. Mask repaired spans rather than trusting fabricated timestamps.
            adjusted=0; usable=[]
            for j,item in enumerate(items):
                q=dict(item)
                if abs(raw[2*j]-q["start_time"])>.001 or abs(raw[2*j+1]-q["end_time"])>.001:
                    adjusted+=len(normalize(q["text"]));q["end_time"]=q["start_time"]
                usable.append(q)
            labels=frame_labels(texts[i],usable,frames=count,fps=fps,audio_seconds=samples/16000)
            result=dict(id=i,manifest_sha=MANIFEST,revision=REVISION,frames=count,container_frames=reported,fps=fps,
                audio_seconds=samples/16000,video_seconds=count/fps,duration_delta_seconds=count/fps-samples/16000,
                adjusted_chars=adjusted,raw_timestamps=raw,decoded=items,seconds=time.monotonic()-started,**labels)
            write(fn,result)
            del output,inputs
            print("preflight",i,labels["valid_chars"],labels["reference_chars"],"adjusted",adjusted,"seconds",round(result["seconds"],2),flush=True)
            guard(run)
    rows=[json.loads((results/(i+".json")).read_text()) for i in ids]
    n=sum(r["reference_chars"] for r in rows); valid=sum(r["valid_chars"] for r in rows)
    passed=sum(r["valid_fraction"]>=.95 for r in rows)
    reasons=collections.Counter()
    for r in rows:reasons.update(r["reasons"])
    write(run/"alignment-preflight-summary.json",dict(clips=len(rows),chars=n,valid_chars=valid,valid_fraction=valid/n,pass_samples=passed,
        coverage_gate=valid/n>=.95 and passed/len(rows)>=.90,reasons=dict(reasons),adjusted_chars=sum(r["adjusted_chars"] for r in rows),
        max_abs_duration_delta=max(abs(r["duration_delta_seconds"]) for r in rows),av_sync_review="pending; duration is not offset",manifest_sha=MANIFEST,revision=REVISION))
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--data",type=pathlib.Path,required=True);a.add_argument("--run",type=pathlib.Path,required=True);a.add_argument("--worker",action="store_true");a=a.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    if a.worker:return worker(a.data,a.run)
    import fcntl
    with (a.run/"aligner-worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=a.run/"aligner-status.json";p=None
        try:
            assert guard(a.run)["free_pct"]>=35
            write(status,dict(state="running",guard=guard(a.run),time=time.time()))
            env=os.environ.copy();env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTORCH_ENABLE_MPS_FALLBACK="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
            p=subprocess.Popen([sys.executable,"-u","-m","training.datasets.speaker_alignment_preflight","--data",str(a.data),"--run",str(a.run),"--worker"],env=env)
            while True:
                try: ret=p.wait(timeout=5);break
                except subprocess.TimeoutExpired: guard(a.run)
            if ret:raise RuntimeError(f"worker exit {ret}")
            write(status,dict(state="complete",guard=guard(a.run),time=time.time()))
        except BaseException as e:
            if p and p.poll() is None:
                p.terminate()
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            write(status,dict(state="stopped",error=str(e),time=time.time()))
            raise
if __name__=="__main__": main()
