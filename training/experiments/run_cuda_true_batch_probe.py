"""Wait for verified accumulation evaluation; only then test actual padded batching."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.experiments.recrop_scale_ctc import write
def load(p):return json.loads(p.read_text())
def alive(pid):
    p=pathlib.Path(f"/proc/{pid}/stat")
    return p.exists() and not p.read_text().split(") ",1)[1].startswith("Z")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    assert os.uname().sysname=="Linux" and os.getpriority(os.PRIO_PROCESS,0)>=15
    r=a.run;r.mkdir(exist_ok=True,parents=True)
    q=r.parent/"cuda-accum-quality-20261227"
    stage="wait-quality"
    def status(state,stage,**kw):write(r/"status.json",dict(state=state,stage=stage,time=time.time(),**kw))
    with(r/"probe.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status("running",stage)
        try:
            while True:
                s=load(q/"status.json")
                if s["state"]=="complete":break
                if s["state"] in ("deferred","stopped") or not alive(int((q/"quality.pid").read_text())):
                    status("deferred","quality-not-complete")
                    return
                time.sleep(15)
            result=load(q/"verified-summary.json")
            assert result["state"]=="verified"
            if any(c["gate"] for c in result["comparisons"]):
                status("deferred","candidate-confirmation")
                return
            base=[sys.executable,"-u","-m","training.experiments.cuda_true_batch_probe","--data",str(a.data),"--run",str(r)]
            stage="actual-cuda-smoke"
            status("running",stage)
            if not (r/"smoke-result.json").exists():
                with(r/"smoke.log").open("ab") as log:subprocess.run(base+["--phase","smoke"],stdout=log,stderr=subprocess.STDOUT,check=True)
            assert load(r/"smoke-result.json")["state"]=="passed"
            completed=[]
            for batch in (1,2,4):
                for mode in ("accum","true"):
                    stage=f"{mode}-batch{batch}"
                    status("running",stage,completed=completed)
                    path=r/(stage+"-result.json")
                    if not path.exists():
                        with(r/(stage+".log")).open("ab") as log:subprocess.run(base+["--phase","bench","--mode",mode,"--batch",str(batch)],stdout=log,stderr=subprocess.STDOUT,check=True)
                    out=load(path)
                    assert out["state"]=="passed" and out["timed_examples"]==100 and out["timed_updates"]==100//batch
                    completed.append(stage)
            status("complete","benchmarks",completed=completed)
        except BaseException as e:
            status("stopped",stage,error=str(e))
            raise
if __name__=="__main__":main()
