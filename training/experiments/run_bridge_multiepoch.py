"""Guarded sequential Exp59 A/B worker; never runs two models concurrently."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.datasets.select_raw_face_train_ranges import guard

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    env=os.environ.copy();env.update(PYTORCH_ENABLE_MPS_FALLBACK="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    def status(state,**kw):
        f=a.run/"status.json";t=f.with_suffix(".tmp");t.write_text(json.dumps(dict(state=state,time=time.time(),**kw)));t.replace(f)
    with (a.run/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);job=None;stage=None
        try:
            for arm in "AB":
                for phase in (("dev",) if a.full else ("smoke","train","dev")):
                    stage=f"{arm}-{phase}"+("-full" if a.full else "");guard(a.run,True);status("running",stage=stage)
                    job=subprocess.Popen([sys.executable,"-u","-m","training.experiments.bridge_multiepoch","--data",str(a.data),"--run",str(a.run),"--arm",arm,"--phase",phase]+(["--full"] if a.full else []),env=env)
                    while True:
                        try:code=job.wait(timeout=5);break
                        except subprocess.TimeoutExpired:guard(a.run)
                    if code:raise RuntimeError(f"{stage} exit {code}")
            status("complete",stage=stage)
        except BaseException as e:
            if job and job.poll() is None:
                job.terminate()
                try:job.wait(timeout=15)
                except subprocess.TimeoutExpired:job.kill();job.wait()
            status("stopped",stage=stage,error=str(e));raise
if __name__=="__main__":main()
