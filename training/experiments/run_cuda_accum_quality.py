"""Wait for the benchmark; train matched K=1/2/4 and verify exact internal dev."""
import argparse
import fcntl
import json
import os
import pathlib
import subprocess
import sys
import time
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
    r=a.run
    os.umask(0o077)
    assert os.uname().sysname=="Linux" and os.getpriority(os.PRIO_PROCESS,0)>=15
    r.mkdir(exist_ok=True,parents=True)
    bench=r.parent/"cuda-accum-bench-20261227"
    prev=r.parent/"cif-query-20261227"
    stage="wait-benchmark"
    def status(state,stage,**kw):
        write(r/"status.json",dict(state=state,stage=stage,time=time.time(),**kw))
    with (r/"quality.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status("running",stage)
        try:
            while True:
                s=load(bench/"status.json")
                if s["state"]=="complete":break
                if s["state"]=="deferred":
                    status("deferred","candidate-full-confirmation")
                    return
                if s["state"]=="stopped":
                    raise RuntimeError("Benchmark stopped; diagnose before quality training")
                if not alive(int((bench/"bench.pid").read_text())):
                    raise RuntimeError("Benchmark exited without success")
                time.sleep(15)
            v=load(prev/"cuda-verified-summary.json")
            assert v["state"]=="verified" and not v["gate"]
            arm="conventional"
            precision="fp32"
            # Fixed quality comparison: FP32 across all arms so precision cannot explain CER.
            for k in (1,2,4):
                b=load(bench/f"{arm}-accum{k}-{precision}-bench-result.json")
                assert b["state"]=="passed" and b["timed_samples"]==100 and b["timed_optimizer_updates"]==100//k
            completed=[]
            for k in (1,2,4):
                stage=f"{arm}-{precision}-K{k}"
                status("running",stage,completed=completed)
                result=r/f"{arm}-accum{k}-{precision}-train-result.json"
                final=r/f"{arm}-accum{k}-{precision}-final.pt"
                if not(result.exists() and final.exists()):
                    before=time.time()
                    with (r/(stage+".log")).open("ab") as log:
                        subprocess.run([sys.executable,"-u","-m","training.experiments.cuda_cif_query_accum_train","--data",str(a.data),"--run",str(r),"--arm",arm,"--phase","train","--precision",precision,"--grad-accum-steps",str(k)],stdout=log,stderr=subprocess.STDOUT,check=True)
                    write(r/(stage+"-wall.json"),dict(start=before,end=time.time()))
                tr=load(result)
                assert tr["state"]=="passed" and tr["processed_samples"]==6336 and tr["optimizer_updates"]==6336//k
                completed.append(dict(k=k,processed_samples=6336,optimizer_updates=tr["optimizer_updates"]))
            stage="verify-checkpoints"
            status("running",stage,completed=completed)
            from training.evaluation.cuda_accum_eval import checkpoint_metadata
            import torch
            torch.set_num_threads(2)
            checkpoint_metadata(r,arm,precision)
            stage="internal-eval"
            status("running",stage,completed=completed)
            with (r/"eval.log").open("ab") as log:
                subprocess.run([sys.executable,"-u","-m","training.evaluation.cuda_accum_eval","--data",str(a.data),"--run",str(r),"--arm",arm,"--precision",precision],stdout=log,stderr=subprocess.STDOUT,check=True)
            stage="verify"
            status("running",stage,completed=completed)
            with (r/"verify.log").open("ab") as log:
                subprocess.run([sys.executable,"-u","-m","training.evaluation.verify_cuda_accum","--run",str(r)],stdout=log,stderr=subprocess.STDOUT,check=True)
            status("complete",stage,completed=completed)
        except BaseException as e:
            status("stopped",stage,error=str(e))
            raise


if __name__=="__main__":main()
