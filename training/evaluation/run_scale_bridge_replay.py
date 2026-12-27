"""Exp58 frozen checkpoint comparison, strict resource guard."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.datasets.select_raw_face_train_ranges import guard
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
 def status(state,stage,**kw):
  x=a.run/"status.json";t=x.with_suffix(".tmp");t.write_text(json.dumps(dict(state=state,stage=stage,time=time.time(),**kw)));t.replace(x)
 with (a.run/"worker.lock").open("a") as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for stage,mod in (("decode","scale_bridge_replay"),):
   guard(a.run);status("running",stage)
   j=subprocess.Popen([sys.executable,"-u","-m","training.evaluation."+mod,"--data",str(a.data),"--run",str(a.run)]+(["--full"] if a.full else []))
   try:
    while True:
     try:code=j.wait(timeout=5);break
     except subprocess.TimeoutExpired:guard(a.run)
    if code!=0:raise RuntimeError(f"{stage} worker exit {code}")
   except BaseException as e:
    if j.poll() is None:
     j.terminate()
     try:j.wait(timeout=15)
     except subprocess.TimeoutExpired:j.kill();j.wait()
    status("stopped",stage,error=str(e));raise
 status("complete","decode")
if __name__=="__main__":main()
