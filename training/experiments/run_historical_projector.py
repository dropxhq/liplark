import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);a.run.mkdir(exist_ok=True);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    def guard():return evaluate_guard(resource_snapshot(a.run),None)
    def status(state,**x):
        dest=a.run/"status.json";tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(dict(state=state,time=time.time(),**x)));tmp.replace(dest)
    env=os.environ.copy();env.update(PYTORCH_ENABLE_MPS_FALLBACK="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false");env.pop("LIPLARK_P1_SWAP_BASELINE",None);env.pop("LIPLARK_KV30_SWAP_BASELINE",None)
    with (a.run/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);job=None
        try:
            for phase in ("prepare","baseline","smoke","train","eval"):
                assert guard()["free_pct"]>=35;status("running",phase=phase,guard=guard())
                job=subprocess.Popen([sys.executable,"-u","-m","training.experiments.historical_projector","--data",str(a.data),"--run",str(a.run),"--phase",phase],env=env)
                while True:
                    try:code=job.wait(timeout=5);break
                    except subprocess.TimeoutExpired:guard()
                if code:raise RuntimeError(f"{phase} exit {code}")
                job=None
            status("complete",guard=guard())
        except BaseException as e:
            if job and job.poll() is None:
                job.terminate()
                try:job.wait(timeout=15)
                except subprocess.TimeoutExpired:job.kill();job.wait()
            status("stopped",error=str(e));raise
if __name__=="__main__":main()
