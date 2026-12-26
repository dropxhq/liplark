"""Serial smoke and matched A/B; no inherited swap allowance."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
def main():
    p=argparse.ArgumentParser()
    for n in ("data","source","run"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    a=p.parse_args();os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
    def guard():return evaluate_guard(resource_snapshot(a.run),None)
    def status(state,**x):
        dest=a.run/"fusion-status.json";tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(dict(state=state,time=time.time(),**x)));tmp.replace(dest)
    env=os.environ.copy();env.update(PYTORCH_ENABLE_MPS_FALLBACK="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false");env.pop("LIPLARK_P1_SWAP_BASELINE",None)
    with (a.run/"fusion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);job=None
        try:
            # Wait for the previous launchd job to completely exit; no overlapping
            # GPU workloads. Never accept a partial or stopped greedy evaluation.
            status("waiting_for_greedy",guard=guard())
            deadline=time.monotonic()+1800
            while True:
                previous=json.loads((a.run/"ab-status.json").read_text())
                listing=subprocess.check_output(["/bin/launchctl","list"],text=True)
                row=next((line.split() for line in listing.splitlines() if line.endswith("local.liplark.projector32-ab")),None)
                if previous["state"]=="complete" and (row is None or row[:2]==["-","0"]):break
                if previous["state"]=="stopped" or (row and row[0]=="-" and row[1]!="0") or time.monotonic()>deadline:
                    raise RuntimeError("greedy prerequisite did not finish successfully")
                guard();time.sleep(10)
            assert guard()["free_pct"]>=35
            status("verifying_greedy",guard=guard())
            job=subprocess.Popen([sys.executable,"-u","-m","training.evaluation.verify_projector_copy","--data",str(a.data),"--source",str(a.source),"--run",str(a.run),"--mode","greedy"],env=env)
            while True:
                try:code=job.wait(timeout=5);break
                except subprocess.TimeoutExpired:guard()
            if code:raise RuntimeError(f"greedy verification exit {code}")
            job=None
            for phase,arm in [("smoke","A"),("smoke","B"),("full","A"),("full","B")]:
                assert guard()["free_pct"]>=35;status("running",phase=phase,arm=arm,guard=guard())
                job=subprocess.Popen([sys.executable,"-u","-m","training.evaluation.projector_copy_fusion","--data",str(a.data),"--source",str(a.source),"--run",str(a.run),"--phase",phase,"--arm",arm],env=env)
                while True:
                    try:code=job.wait(timeout=5);break
                    except subprocess.TimeoutExpired:guard()
                if code:raise RuntimeError(f"{phase} {arm} exit {code}")
                job=None
            status("complete",guard=guard())
        except BaseException as e:
            if job and job.poll() is None:
                job.terminate()
                try:job.wait(timeout=15)
                except subprocess.TimeoutExpired:job.kill();job.wait()
            status("stopped",error=str(e));raise
if __name__=="__main__":main()
