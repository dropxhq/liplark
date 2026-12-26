"""Guarded, one-shot supervisor for ablation 30 smoke; optional experiment-30-only bounded swap allowance."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","reference","run"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--bounded-swap",action="store_true",help="Explicit one-run allowance; fixed boot and baseline")
    p.add_argument("--batch",action="store_true",help="Batch stage; reuse parent single-smoke baseline, never resample")
    p.add_argument("--full",action="store_true",help="Full 647 batch comparison after verified batch smoke")
    a=p.parse_args()
    os.umask(0o077)
    if os.getpriority(os.PRIO_PROCESS,0)<15:
        raise RuntimeError("nice>=15 required")
    run,reference=a.run.resolve(),a.reference.resolve()
    if run==reference or reference in run.parents:
        raise ValueError("independent output directory required")
    if a.full and (not a.batch or not (run.parent/"batch/verified-smoke-summary.json").is_file()):
        raise RuntimeError("full requires verified batch smoke")
    if a.batch and (run.name!=("batch-full" if a.full else "batch") or not (run.parent/"verified-smoke-summary.json").is_file()):
        raise RuntimeError("batch must run in verified single-smoke directory/batch")
    if a.batch and not a.bounded_swap:
        raise RuntimeError("batch stage requires the existing fixed experiment-30 baseline")
    run.mkdir(parents=True,exist_ok=True)
    # OS advisory lock prevents duplicate workers; released even after a crash.
    import fcntl
    with (run/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        baseline=None
        record_path=run/"swap-baseline.json"
        if a.batch:
            parent_record=run.parent/"swap-baseline.json"
            if not parent_record.is_file():
                raise RuntimeError("missing original experiment-30 baseline")
            if record_path.exists() and record_path.read_bytes()!=parent_record.read_bytes():
                raise RuntimeError("batch baseline differs from original")
            if not record_path.exists():
                tmp=record_path.with_suffix(".tmp")
                tmp.write_bytes(parent_record.read_bytes())
                tmp.replace(record_path)
        if a.bounded_swap:
            boot=subprocess.check_output(["/usr/sbin/sysctl","-n","kern.boottime"],text=True).strip()
            if record_path.exists():
                record=json.loads(record_path.read_text())
                if record["boot"]!=boot:
                    raise RuntimeError("Boot changed; bounded swap allowance not reusable")
                baseline=tuple(record["baseline"])
                if a.batch:
                    first=resource_snapshot(run); evaluate_guard(first,baseline)
                    time.sleep(10)
                    now=resource_snapshot(run); evaluate_guard(now,baseline)
                    if min(first["free_pct"],now["free_pct"])<35 or now["swapout_mib"]!=first["swapout_mib"]:
                        raise RuntimeError("batch preflight failed; original baseline preserved")
            else:
                first=resource_snapshot(run)
                time.sleep(10)
                now=resource_snapshot(run)
                if not (first["free_pct"]>=35 and now["free_pct"]>=35
                        and first["swap_mib"]<=3072 and now["swap_mib"]<=3072
                        and first["swapout_mib"]==now["swapout_mib"]
                        and now["swap_mib"]<=first["swap_mib"]+8):
                    raise RuntimeError(f"Bounded swap preflight failed: {first}, {now}")
                baseline=(now["swap_mib"],now["swapout_mib"])
                evaluate_guard(now,baseline)
                tmp=record_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(boot=boot,baseline=baseline)))
                tmp.replace(record_path)
        def guard(): return evaluate_guard(resource_snapshot(run),baseline)
        def status(state,**extra):
            tmp=run/"status.tmp"
            tmp.write_text(json.dumps(dict(state=state,time=time.time(),**extra)))
            tmp.replace(run/"status.json")
        try:
            status("running",guard=guard())
            env=os.environ.copy()
            env["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
            env.pop("LIPLARK_PREFIX_SWAP_BASELINE",None)
            env.pop("LIPLARK_KV30_SWAP_BASELINE",None)
            if baseline is not None:
                env["LIPLARK_KV30_SWAP_BASELINE"]=json.dumps(baseline)
            cmd=[sys.executable,"-m","training.evaluation.qwen_prefix_kv_eval",
                "--data",str(a.data),"--reference",str(reference),"--run",str(run)]
            if a.batch: cmd.append("--batch")
            if a.full: cmd.append("--full")
            job=subprocess.Popen(cmd,env=env)
            try:
                while True:
                    try:
                        code=job.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        guard()
                if code:
                    raise RuntimeError(f"KV smoke failed with code {code}")
            finally:
                if job.poll() is None:
                    job.terminate()
                    try: job.wait(timeout=15)
                    except subprocess.TimeoutExpired: job.kill();job.wait()
            results=run/("full" if a.full else "smoke")
            if len(list(results.glob("*.json")))!=(647 if a.full else 15):
                raise RuntimeError("incomplete validation")
            status("complete",guard=guard())
        except Exception as e:
            status("stopped",error=str(e))
            raise

if __name__=="__main__": main()
