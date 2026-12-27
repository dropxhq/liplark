"""Serial Exp60 supervisor. Only smoke by default; full requires explicitly verified smoke."""
import argparse,fcntl,json,os,pathlib,subprocess,sys,time,traceback
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
def write(p,o):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(o,sort_keys=True));t.replace(p)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    lock=(a.run/"worker.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s=a.run/"worker-status.json"
    def run(arm,phase,extra=()):
        stage=f"{arm}-{phase}"+("-50" if extra else "")
        write(s,dict(state="running",stage=stage,time=time.time()))
        subprocess.run([sys.executable,"-u","-m","training.experiments.visual_deep_scale","--data",str(a.data),"--run",str(a.run),"--arm",arm,"--phase",phase,*extra],check=True)
    try:
        if a.full:
            v=json.loads((a.run/"smoke-verified.json").read_text());assert v["state"]=="verified" and all(sha(a.run/f"{arm}-smoke-final.pt")==v["arms"][arm]["checkpoint_sha"] for arm in "AB")
            for arm in "AB":run(arm,"train");run(arm,"dev")
        else:
            for arm in "AB":
                if not (a.run/f"{arm}-smoke-final.pt").exists():
                    mm=a.run/f"{arm}-smoke-metrics.json"
                    done=max((x["step"] for x in json.loads(mm.read_text())["observations"]),default=0) if mm.exists() else 0
                    if done<50:run(arm,"smoke",("--stop-after","50"))
                    run(arm,"smoke")
        write(s,dict(state="complete",stage="full" if a.full else "smoke",time=time.time()))
    except BaseException as ex:
        write(s,dict(state="stopped",stage=json.loads(s.read_text())["stage"] if s.exists() else "startup",error=str(ex),time=time.time()));raise
if __name__=="__main__":main()
