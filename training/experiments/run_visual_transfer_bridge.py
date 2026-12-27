"""Wait for Exp61 cache exit0, independently verify then run matched bridge serially."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.datasets.select_raw_face_train_ranges import guard
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 def status(state,stage,**kw):
  f=a.run/"bridge-status.json";t=f.with_suffix(".tmp");t.write_text(json.dumps(dict(state=state,stage=stage,time=time.time(),**kw)));t.replace(f)
 def run(mod,extra=()):
  guard(a.run,True);subprocess.run([sys.executable,"-u","-m",mod,"--data",str(a.data),"--run",str(a.run),*extra],check=True)
 with (a.run/"bridge.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);stage="wait-cache"
  try:
   if a.full:
    stage="dev-full";status("running",stage);run("training.experiments.visual_transfer_bridge",["--phase","dev","--full"])
   else:
    status("running",stage)
    import re
    while True:
     z=subprocess.run(["launchctl","print",f"gui/{os.getuid()}/local.liplark.visual-transfer-cache"],capture_output=True,text=True)
     if z.returncode!=0:
      assert (a.run/"cache-verified.json").exists(),"cache missing without verified results";break
     if re.search(r"\bstate = not running",z.stdout):
      assert re.search(r"last exit code = 0\b",z.stdout),"cache failed; inspect error.log";break
     time.sleep(10)
    if not (a.run/"cache-verified.json").exists():
     stage="verify-cache";status("running",stage);run("training.evaluation.verify_visual_transfer_cache")
    if not (a.run/"smoke-result.json").exists():
     stage="smoke";status("running",stage);run("training.experiments.visual_transfer_bridge",["--phase","smoke"])
    s=json.loads((a.run/"smoke-result.json").read_text());assert s["state"]=="passed" and s["steps"]==100 and s["initial_sha"]!=s["final_sha"]
    stage="train";status("running",stage);run("training.experiments.visual_transfer_bridge",["--phase","train"])
    stage="dev-pilot";status("running",stage);run("training.experiments.visual_transfer_bridge",["--phase","dev"])
   status("complete",stage)
  except BaseException as e:status("stopped",stage,error=str(e));raise
if __name__=="__main__":main()
