"""Serial shared count fit, A/B smoke and matched training; no concurrent GPU work."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time
from training.datasets.select_raw_face_train_ranges import guard
from training.experiments.recrop_scale_ctc import write
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 assert os.getpriority(os.PRIO_PROCESS,0)>=15
 def run(mod,extra=()):
  guard(a.run,True);subprocess.run([sys.executable,"-u","-m",mod,"--data",str(a.data),"--run",str(a.run),*extra],check=True)
 def status(state,stage,**kw):write(a.run/"status.json",dict(state=state,stage=stage,time=time.time(),**kw))
 with (a.run/"lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);stage="count"
  try:
   if not (a.run/"count-verified.json").exists():status("running",stage);run("training.experiments.cif_count_fit")
   for arm in ("A","B"):
    stage=arm+"-smoke"
    if not (a.run/f"{arm}-smoke-result.json").exists():status("running",stage);run("training.experiments.cif_query_train",["--arm",arm,"--phase","smoke"])
   sa,sb=[json.loads((a.run/f"{arm}-smoke-result.json").read_text()) for arm in ("A","B")]
   assert sa["initial_sha"]==sb["initial_sha"] and sa["config"]["trainable_params"]==sb["config"]["trainable_params"] and all(s["state"]=="passed" and s["steps"]==100 and s["initial_sha"]!=s["final_sha"] for s in (sa,sb))
   for arm in ("A","B"):
    stage=arm+"-train";status("running",stage);run("training.experiments.cif_query_train",["--arm",arm,"--phase","train"])
   status("complete","train")
  except BaseException as e:status("stopped",stage,error=str(e));raise
if __name__=="__main__":main()
