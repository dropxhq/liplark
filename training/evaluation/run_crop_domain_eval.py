"""Serial caching and matched A/B fit using existing local data."""
import argparse,os,sys,pathlib,subprocess,time,json,fcntl
from training.datasets.select_raw_face_train_ranges import guard
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 a.run.mkdir(parents=True,exist_ok=True);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 with (a.run/"worker.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  tasks=[] if a.full else [("cache","training.experiments.crop_domain_features",[])]
  tasks += [(arm+("-full" if a.full else "-pilot"),"training.evaluation.crop_domain_eval",["--arm",arm]+(["--full"] if a.full else [])) for arm in ("A","B")]
  for name,module,extra in tasks:
   guard(a.run,True);done=a.run/(name+".done")
   if done.exists():continue
   (a.run/"status.json").write_text(json.dumps(dict(state="running",phase=name,time=time.time())))
   with (a.run/(name+".log")).open("a") as log:
    cmd=[sys.executable,"-m",module,"--data",str(a.data),"--run",str(a.run),*extra]
    job=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    try:
     while True:
      try:code=job.wait(timeout=5);break
      except subprocess.TimeoutExpired:guard(a.run)
     if code:raise RuntimeError(f"{name} exit {code}")
    finally:
     if job.poll() is None:
      job.terminate()
      try:job.wait(timeout=15)
      except subprocess.TimeoutExpired:job.kill();job.wait()
   done.write_text("exit0");print("COMPLETE",name,flush=True)
  (a.run/"status.json").write_text(json.dumps(dict(state="complete",time=time.time())))
if __name__=="__main__":main()
