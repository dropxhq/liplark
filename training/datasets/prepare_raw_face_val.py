"""Download and verify only authorized public Chinese-LiPS raw val ZIP.
No training or extraction; check manifest matches and disk guard.
"""
import argparse,csv,hashlib,json,os,pathlib,shutil,subprocess,time,zipfile
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
REV="db96948538811029011eee44602438a26710ecd9"
SIZE=4323838539
SHA="ad269ed26ceb09b2a16091191f07c2fc39a27941fa8675607f706b4d4f34c611"
URL=f"https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/{REV}/val.zip"
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    run=a.run;run.mkdir(exist_ok=True);dest=run/"val.zip";part=run/"val.zip.part"
    def guard():
        g=evaluate_guard(resource_snapshot(run),None)
        remaining=max(0,SIZE-(part.stat().st_size if part.exists() else 0)) if not dest.exists() else 0
        assert shutil.disk_usage(run).free>20*2**30+remaining
        return g
    def state(s,**x):
        p=run/"status.json";t=p.with_suffix(".tmp");t.write_text(json.dumps(dict(state=s,time=time.time(),revision=REV,expected_bytes=SIZE,expected_sha=SHA,**x)));t.replace(p)
    job=None
    try:
        guard();state("downloading",guard=guard())
        if not dest.exists():
            if not part.exists() or part.stat().st_size<SIZE:
                job=subprocess.Popen(["/usr/bin/curl","--fail","--location","--continue-at","-","--limit-rate","6M","--connect-timeout","20","--retry","2","--retry-delay","5","--output",str(part),URL])
                while True:
                    try:rc=job.wait(timeout=5);break
                    except subprocess.TimeoutExpired:guard()
                assert rc==0,rc
            assert part.stat().st_size==SIZE
            with part.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
            assert actual==SHA,(actual,SHA);part.replace(dest)
        assert dest.stat().st_size==SIZE
        with dest.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==SHA
        with (a.data/"meta_valid.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
        with zipfile.ZipFile(dest) as z:
            face={pathlib.PurePosixPath(n).name.removesuffix("_FACE.mp4"):n for n in z.namelist() if n.endswith("_FACE.mp4") and "/FACE/" in n}
            match={r["ID"]:face[r["ID"]] for r in rows if r["ID"] in face}
            # Record actual coverage rather than guessing that every file follows a specific filename.
            m=dict(revision=REV,sha256=SHA,size=SIZE,metadata_count=len(rows),raw_face_count=len(face),matched=len(match),missing_ids=[r["ID"] for r in rows if r["ID"] not in match],members=match)
            (run/"face-val-manifest.json").write_text(json.dumps(m,ensure_ascii=False))
        state("complete",matched=len(match),metadata_count=len(rows),raw_face_count=len(face),guard=guard())
    except BaseException as e:
        if job and job.poll() is None:job.terminate();job.wait(timeout=15)
        state("stopped",error=str(e));raise
if __name__=="__main__":main()
