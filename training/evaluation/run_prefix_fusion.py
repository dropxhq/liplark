"""Ablation 29 serial guard supervisor. User-authorized historical swap only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from training.experiments.paired_visual_ctc import resource_snapshot, evaluate_guard

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--historical-swap", action="store_true")
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    os.umask(0o077)
    if os.getpriority(os.PRIO_PROCESS,0)<15:
        raise RuntimeError("nice>=15 required")
    run=a.run
    env=os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
    env.pop("LIPLARK_PREFIX_SWAP_BASELINE",None)
    baseline=None
    if a.historical_swap:
        boot=subprocess.check_output(["/usr/sbin/sysctl","-n","kern.boottime"],text=True).strip()
        rec=run/"swap-baseline.json"
        if rec.exists():
            record=json.loads(rec.read_text())
            if record["boot"]!=boot:
                raise RuntimeError("Boot changed: use ordinary guard")
            baseline=tuple(record["baseline"])
        else:
            first=resource_snapshot(run);time.sleep(10);now=resource_snapshot(run)
            if not (first["free_pct"]>=35 and now["free_pct"]>=35 and first["swap_mib"]<=3072 and now["swap_mib"]<=3072 and first["swapout_mib"]==now["swapout_mib"] and now["swap_mib"]<=first["swap_mib"]+8):
                raise RuntimeError(f"Historical swap preflight failed: {first}, {now}")
            baseline=(now["swap_mib"],now["swapout_mib"])
            evaluate_guard(now,baseline)
            tmp=rec.with_suffix(".tmp");tmp.write_text(json.dumps(dict(boot=boot,baseline=baseline)));tmp.replace(rec)
        env["LIPLARK_PREFIX_SWAP_BASELINE"]=json.dumps(baseline)
    def guard():
        return evaluate_guard(resource_snapshot(run),baseline)
    def status(state,**extra):
        tmp=run/"status.tmp";tmp.write_text(json.dumps(dict(state=state,time=time.time(),**extra)));tmp.replace(run/"status.json")
    try:
        print("GUARD",guard(),flush=True)
        for label,module,flags in [
            ("ctc-cache","training.evaluation.ctc_prefix_experiment",["--phase","cache"]),
            ("qwen-full" if a.full else "qwen-smoke","training.evaluation.qwen_prefix_eval",["--full"] if a.full else [])]:
            status("running",phase=label,guard=guard())
            cmd=[sys.executable,"-m",module,"--data",str(a.data),"--run",str(run),*flags]
            job=subprocess.Popen(cmd,env=env)
            try:
                while True:
                    try:
                        code=job.wait(timeout=10);break
                    except subprocess.TimeoutExpired: guard()
                if code: raise RuntimeError(f"{label} failed with code {code}")
            finally:
                if job.poll() is None:
                    job.terminate()
                    try: job.wait(timeout=15)
                    except subprocess.TimeoutExpired: job.kill(); job.wait()
        status("complete",guard=guard())
    except Exception as e:
        status("stopped",error=str(e))
        raise
if __name__=="__main__": main()
