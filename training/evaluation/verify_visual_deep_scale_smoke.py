"""Independent resource and provenance verifier for Exp60's 100-step per-arm smoke."""
import argparse,json,os,pathlib,statistics,math
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.experiments.visual_deep_scale import EXPECTED,write
def main():
 p=argparse.ArgumentParser();p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--data",type=pathlib.Path,required=True);a=p.parse_args()
 assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True);r=a.run
 assert json.loads((r/"worker-status.json").read_text())["state"]=="complete"
 assert sha(r/"fit-manifest.json")==EXPECTED
 import torch
 torch.set_num_threads(2);arms={};configs={}
 for arm,depth in (("A",1),("B",4)):
    guard(r);p0=r/f"{arm}-smoke-final.pt";p1=r/f"{arm}-smoke-latest.pt";m=json.loads((r/f"{arm}-smoke-metrics.json").read_text())
    c=torch.load(p0,map_location="cpu",weights_only=True);latest=torch.load(p1,map_location="cpu",weights_only=True)
    cfg=c["config"];assert cfg==latest["config"]==m["config"] and cfg["arm"]==arm and cfg["manifest"]==EXPECTED and cfg["phase"]=="smoke" and cfg["steps"]==c["n"]==latest["n"]==100 and cfg["depth"]==depth
    assert cfg["trainable_vision"]==14204160*depth and cfg["input"]=="stream_96_center88"
    assert all(torch.isfinite(v).all() for k in ("head","blocks") for v in c[k].values() if v.is_floating_point())
    assert all(torch.equal(c[k][n],latest[k][n]) for k in ("head","blocks") for n in c[k])
    counts=[float(v["step"]) for v in latest["opt"]["state"].values() if "step" in v];assert counts and max(counts)==min(counts)==100
    obs=m["observations"];assert len(obs)==100 and [x["step"] for x in obs]==list(range(1,101)) and 50 in m["resumes"]
    assert sum(x["condition"]=="still" for x in obs)==4 and max(x["frames"] for x in obs)==462
    assert all(math.isfinite(x["loss"]) and math.isfinite(x["grad"]) and x["grad"]>0 and x["seconds"]>0 and x["free"]>=25 and x["swap"]<=256 and x["disk"]>20 for x in obs)
    configs[arm]={k:v for k,v in cfg.items() if k not in ("arm","depth","trainable_vision")}
    secs=[x["seconds"] for x in obs];arms[arm]=dict(checkpoint_sha=sha(p0),latest_sha=sha(p1),config=cfg,observations_sha=sha(r/f"{arm}-smoke-metrics.json"),mean_step_s=statistics.mean(secs),median_step_s=statistics.median(secs),peak_driver_gib=max(x["mps_driver_bytes"] for x in obs)/2**30,min_free=min(x["free"] for x in obs),max_swap=max(x["swap"] for x in obs),min_disk=min(x["disk"] for x in obs),compute_only_est_hours=statistics.mean(secs)*41472/3600,frames=[(x["frames"],x["condition"]) for x in obs])
    del c,latest
 assert configs["A"]==configs["B"] and arms["A"]["frames"]==arms["B"]["frames"]
 for arm in arms:del arms[arm]["frames"]
 out=dict(state="verified",manifest_sha=EXPECTED,arms=arms);write(r/"smoke-verified.json",out);print(json.dumps(out,indent=2))
if __name__=="__main__":main()
