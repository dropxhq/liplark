"""Queue exact internal three-arm CUDA evaluation only after both trainings finish."""
import argparse,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
from training.experiments.recrop_scale_ctc import write
from training.evaluation.ctc_prefix_experiment import sha
def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 def status(state,stage,**kw):write(r/"cuda-eval-supervisor.json",dict(state=state,stage=stage,time=time.time(),**kw))
 with (r/"cuda-eval.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  stage="wait-train";status("running",stage)
  try:
   while True:
    st=load(r/"status.json")
    if st["state"]=="complete":break
    if st["state"]=="stopped":raise RuntimeError("Training stopped; diagnose before evaluation")
    pid=int((r/"cuda-train.pid").read_text());stat=pathlib.Path(f"/proc/{pid}/stat")
    if not stat.exists() or stat.read_text().split(") ",1)[1].startswith("Z"):raise RuntimeError("Training process exited without success")
    time.sleep(10)
   stage="verify-checkpoints";status("running",stage)
   import torch
   torch.set_num_threads(2)
   sm=[load(r/f"{arm}-smoke-result.json") for arm in ("A","B")]
   assert sm[0]["initial_sha"]==sm[1]["initial_sha"] and all(v["state"]=="passed" and v["steps"]==100 for v in sm)
   hashes={}
   for arm,s in zip(("A","B"),sm):
    path=r/f"{arm}-final.pt";ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["n"]==6336 and ck["config"]==s["config"] and ck["config"]["count_sha"]==sha(r/"count.pt")
    h=hashlib.sha256()
    for k,v in ck["bridge"].items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    assert h.hexdigest()==ck["bridge_weight_sha"] and h.hexdigest()!=s["initial_sha"]
    hashes[arm]=sha(path);del ck
   write(r/"cuda-training-verified.json",dict(state="verified",steps=6336,checkpoints=hashes))
   stage="internal-eval";status("running",stage)
   # exit train process before allocating any GPU model; only CPU torch imported in supervisor.
   subprocess.run([sys.executable,"-u","-m","training.evaluation.cuda_cif_query_eval","--data",str(a.data),"--run",str(r),"--phase","internal"],check=True)
   stage="verify-eval";status("running",stage)
   subprocess.run([sys.executable,"-u","-m","training.evaluation.verify_cuda_cif_query","--run",str(r)],check=True)
   status("complete",stage)
  except BaseException as e:status("stopped",stage,error=str(e));raise
if __name__=="__main__":main()
