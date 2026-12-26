"""Experiment37: deterministic speaker/length-matched 2048 new fit videos.
No dev/locked videos, audio or predictions used in selection.
"""
import argparse,collections,csv,hashlib,json,pathlib,random,tempfile,zipfile
from training.evaluation.cer import normalize
from training.evaluation.ctc_prefix_experiment import sha,atomic_json
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
SOURCE="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
START="8aa7b390ee0ac85d50ea03303b43ff69740b325210db8d9f28ac550c5aafe973"
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();a.run.mkdir(parents=True,exist_ok=True)
    root=a.data/"qwen-asr-vision";src=root/"speaker-invariant-20261225/manifest.json";assert sha(src)==SOURCE
    assert sha(root/"articulatory-20261225/A-visual-final.pt")==START
    m=json.loads(src.read_text());assert sha(a.data/"meta_train.csv")==m["metadata_sha"]["meta_train.csv"]
    fit=m["sets"]["fit_real"];still=m["sets"]["fit_still_source"];fitset=set(m["split_speakers"]["fit"]);assert len(fit)==2048 and len(fitset)==145
    reserved={x["id"] for x in fit+still};assert len(reserved)==2080
    pools=collections.defaultdict(list);ref={}
    # Only fit-speaker text is read, dev and locked records are not normalized or stored.
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            ident=row["ID"];speaker=ident.split("_")[0]
            if speaker not in fitset:continue
            t=normalize(row["TEXT"]);ref[ident]=t
            if 3<=len(t)<=83 and ident not in reserved:pools[speaker].append(dict(id=ident,speaker=speaker,chars=len(t),text_sha=hashlib.sha256(t.encode()).hexdigest()))
    assert all(hashlib.sha256(ref[x["id"]].encode()).hexdigest()==x["text_sha"] for x in fit+still)
    rng=random.Random(370025)
    for group in pools.values():rng.shuffle(group)
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (a.data/"cnvsrc2025-source/VSR/datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]
    charid={c:i for i,c in enumerate(chars)}
    import cv2
    cv2.setNumThreads(1)
    result=[];rejected=[];used=set()
    with zipfile.ZipFile(a.data/"processed_train.zip") as z,tempfile.TemporaryDirectory(dir=a.run) as tmp:
        path=pathlib.Path(tmp)/"video.mp4";names=set(z.namelist())
        def check(row):
            name=f'processed_train/{row["id"]}.mp4'
            if name not in names:return None,"missing"
            raw=z.read(name);path.write_bytes(raw);cap=cv2.VideoCapture(str(path));n=0
            try:
                if not 24.5<=cap.get(cv2.CAP_PROP_FPS)<=25.5:return None,"fps"
                while True:
                    ok,bgr=cap.read()
                    if not ok:break
                    if bgr.shape[:2]!=(96,96):return None,"shape"
                    n+=1
                    if n>600:return None,"too_long"
            finally:cap.release()
            t=[charid.get(c,charid["<unk>"]) for c in ref[row["id"]]]
            if n<max(10,len(t)+sum(x==y for x,y in zip(t,t[1:]))):return None,"ctc_length"
            info=z.getinfo(name)
            return dict(**row,frames=n,video_sha=hashlib.sha256(raw).hexdigest(),video_crc=info.CRC,video_bytes=info.file_size),None
        for j,orig in enumerate(fit):
            if j%32==0:evaluate_guard(resource_snapshot(a.run))
            candidates=sorted((x for x in pools[orig["speaker"]] if x["id"] not in used),key=lambda x:abs(x["chars"]-orig["chars"]))
            for candidate in candidates:
                used.add(candidate["id"]);v,why=check(candidate)
                if v is None:rejected.append({"id":candidate["id"],"reason":why});continue
                v["paired_old_id"]=orig["id"];v["paired_old_chars"]=orig["chars"];result.append(v);break
            else:raise RuntimeError(f'insufficient eligible videos for speaker {orig["speaker"]}')
            if (j+1)%128==0:print("PREP",j+1,len(fit),flush=True)
    assert len(result)==2048 and len({x["id"] for x in result})==2048
    assert not {x["id"] for x in result}&reserved
    assert collections.Counter(x["speaker"] for x in result)==collections.Counter(x["speaker"] for x in fit)
    stat=(a.data/"processed_train.zip").stat()
    out=dict(source_manifest=SOURCE,start_sha=START,meta_sha=m["metadata_sha"]["meta_train.csv"],zip_size=stat.st_size,zip_mtime_ns=stat.st_mtime_ns,seed=370025,fit_old=fit,fit_new=result,fit_still=still,dev=m["sets"]["dev_real"],dev_still=m["sets"]["dev_still_source"],rejected=rejected)
    atomic_json(a.run/"manifest.json",out)
    print(json.dumps(dict(manifest_sha=sha(a.run/"manifest.json"),new=len(result),speakers=len({r["speaker"] for r in result}),rejected=collections.Counter(x["reason"] for x in rejected),old_chars=sum(x["chars"] for x in fit),new_chars=sum(x["chars"] for x in result),new_frames=sum(x["frames"] for x in result),length_delta_max=max(abs(x["chars"]-x["paired_old_chars"]) for x in result)),ensure_ascii=False))
if __name__=="__main__":main()
