"""Serial, supervised experiment37 shared + A/B with default resource thresholds only."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    run=a.run
    def guard():return evaluate_guard(resource_snapshot(run),None)
    def status(state,**fields):
        path=run/"visual-status.json";tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(dict(state=state,time=time.time(),**fields)));tmp.replace(path)
    env=os.environ.copy();env.update(PYTORCH_ENABLE_MPS_FALLBACK="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    env.pop("LIPLARK_P1_SWAP_BASELINE",None)
    with (run/"visual-worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);job=None;stage=None
        try:
            assert guard()["free_pct"]>=35
            for arm,phase in (("common","smoke"),("common","train"),("A","smoke"),("B","smoke"),("A","train"),("B","train"),("A","dev"),("B","dev")):
                if True:
                    stage=f"{arm}-{phase}";status("running",stage=stage,guard=guard())
                    job=subprocess.Popen([sys.executable,"-u","-m","training.experiments.visual_scale_ctc","--data",str(a.data),"--run",str(run),"--arm",arm,"--phase",phase],env=env)
                    while True:
                        try:code=job.wait(timeout=5);break
                        except subprocess.TimeoutExpired:guard()
                    if code:raise RuntimeError(f"{stage}: worker exit {code}")
                    guard()
            status("complete",stage=stage,guard=guard())
        except BaseException as e:
            if job and job.poll() is None:
                job.terminate()
                try:job.wait(timeout=15)
                except subprocess.TimeoutExpired:job.kill();job.wait()
            status("stopped",stage=stage,error=str(e));raise
if __name__=="__main__":main()
