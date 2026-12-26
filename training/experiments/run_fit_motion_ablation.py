"""Serial resource-guarded Exp40 smoke, matched training, component-dev evaluation."""
import argparse,json,os,pathlib,subprocess,sys,time
from training.datasets.select_raw_face_train_ranges import guard

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();assert os.getpriority(os.PRIO_PROCESS,0)>=15
    os.umask(0o077)
    import fcntl
    with (a.run/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=[("A","smoke"),("B","smoke"),("A","train"),("B","train"),("base","eval"),("A","eval"),("B","eval")]
        def status(state,**kw):
            tmp=a.run/"status.tmp";tmp.write_text(json.dumps(dict(state=state,time=time.time(),**kw)));tmp.replace(a.run/"status.json")
        env=os.environ.copy();env["PYTORCH_ENABLE_MPS_FALLBACK"]="0";env.pop("LIPLARK_PREFIX_SWAP_BASELINE",None);env.pop("LIPLARK_KV30_SWAP_BASELINE",None)
        for arm,phase in tasks:
            guard(a.run,True);marker=a.run/f"{arm}-{phase}.done"
            if marker.exists():continue
            status("running",arm=arm,phase=phase)
            cmd=[sys.executable,"-m","training.experiments.fit_motion_ablation","--data",str(a.data),"--run",str(a.run),"--arm",arm,"--phase",phase]
            with (a.run/f"{arm}-{phase}.log").open("a") as log:
                job=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                try:
                    while True:
                        try:code=job.wait(timeout=5);break
                        except subprocess.TimeoutExpired:guard(a.run)
                    if code:raise RuntimeError(f"{arm}-{phase} exit {code}; see phase log")
                finally:
                    if job.poll() is None:
                        job.terminate()
                        try:job.wait(timeout=15)
                        except subprocess.TimeoutExpired:job.kill();job.wait()
            marker.write_text("exit0")
            print("COMPLETE",arm,phase,flush=True)
        status("complete")
if __name__=="__main__":main()
