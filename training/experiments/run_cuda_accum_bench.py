"""Run the matched FP32 / Qwen-FP16 throughput pilot after Exp63 verification."""
import argparse
import fcntl
import json
import os
import pathlib
import subprocess
import sys
import time
from training.experiments.recrop_scale_ctc import write

def load(p):
    return json.loads(p.read_text())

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
    r=a.run
    r.mkdir(exist_ok=True,parents=True)
    prev=r.parent/"cif-query-20261227"
    def status(state,stage,**kw):
        write(r/"status.json",dict(state=state,stage=stage,time=time.time(),**kw))
    with (r/"bench.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage="wait-exp63-eval"
        status("running",stage)
        try:
            while True:
                ver=load(prev/"cuda-eval-supervisor.json")
                if ver["state"]=="complete":
                    break
                if ver["state"]=="stopped":
                    raise RuntimeError("Exp63 evaluation stopped; diagnose before pilot")
                if not alive(int((prev/"cuda-eval.pid").read_text())):
                    raise RuntimeError("Exp63 supervisor exited without success")
                time.sleep(15)
            # A verified CIF candidate needs its preregistered confirmation before further training.
            result=load(prev/"cuda-verified-summary.json")
            assert result["state"]=="verified"
            if result["gate"]:
                status("deferred","candidate-full-confirmation")
                return
            # No CIF promotion: bench the validated conventional Exp61 architecture.
            arm="conventional"
            from training.evaluation.cuda_native_runtime import CudaGuard
            results=[]
            for prec in ("fp32","qwen-fp16"):
                for k in (1,2,4):
                    stage=f"{arm}-{prec}-K{k}"
                    status("running",stage,completed=results)
                    CudaGuard(r)(True)
                    output=r/f"{arm}-accum{k}-{prec}-bench-result.json"
                    if output.exists():
                        out=load(output)
                        assert out["state"]=="passed" and out["config"]["arm"]==arm and out["config"]["precision"]==prec and out["config"]["grad_accum_steps"]==k and out["timed_samples"]==100
                        results.append(dict(stage=stage,state="passed",file=output.name))
                        continue
                    before=time.time()
                    download=a.data/"raw-train-20261227"/"status.json"
                    download_before=load(download) if download.exists() else None
                    with (r/(stage+".log")).open("ab") as log:
                        proc=subprocess.run([sys.executable,"-u","-m","training.experiments.cuda_cif_query_accum_train","--data",str(a.data),"--run",str(r),"--arm",arm,"--phase","bench","--precision",prec,"--grad-accum-steps",str(k)],stdout=log,stderr=subprocess.STDOUT)
                    if proc.returncode:
                        results.append(dict(stage=stage,state="failed",returncode=proc.returncode))
                        status("stopped",stage,completed=results)
                        raise RuntimeError(f"{stage} failed; inspect logs and resources before retry")
                    out=load(output)
                    assert out["state"]=="passed" and out["processed_samples"]==120 and out["timed_samples"]==100 and out["timed_optimizer_updates"]==100//k
                    write(r/(stage+"-environment.json"),dict(start=before,end=time.time(),download_before=download_before,download_after=load(download) if download.exists() else None))
                    results.append(dict(stage=stage,state="passed",file=output.name))
            status("complete","bench",completed=results)
        except BaseException as e:
            status("stopped",stage,error=str(e))
            raise

if __name__=="__main__":
    main()
