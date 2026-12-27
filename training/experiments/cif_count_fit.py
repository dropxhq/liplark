"""Fit-only shared duration/content count prior; freeze identically for both arms."""
from training.storage import save_checkpoint
import argparse,hashlib,json,os,pathlib,torch
from torch.nn import functional as F
from training.experiments.cif_query import Count
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.experiments.recrop_scale_ctc import write
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();d,r=a.data,a.run
 assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(r,True);torch.set_num_threads(2);torch.manual_seed(630127)
 old=r.parent/"visual-bridge-transfer-20261227";root=d/"qwen-asr-vision"
 spec=old.parent/"bridge-multiepoch-20261226/train-manifest.json";fm=old/"fit-feature-manifest.json";cache=json.loads((old/"cache-verified.json").read_text());assert sha(fm)==cache["fit_sha"] and sha(spec)==cache["train_sha"]
 fit=set(json.loads((root/"speaker-invariant-20261225/manifest.json").read_text())["split_speakers"]["fit"])
 rows=[x for x in json.loads(spec.read_text())["rows"] if x["row"]["condition"]=="real"];assert len(rows)==6144 and all(x["row"]["split"]=="train" and x["row"]["id"].split("_")[0] in fit for x in rows)
 rows=sorted(rows,key=lambda x:hashlib.sha256(("count630127:"+x["row"]["id"]).encode()).hexdigest())[:1024];assert len({x["row"]["id"].split("_")[0] for x in rows})>=100
 fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
 v=root/"visual-deep-scale-20261226/B-train-final.pt";assert sha(v)==cache["visual_sha"];ck=torch.load(v,map_location="cpu",weights_only=True,mmap=True);w=ck["head"]["weight"].clone().float();b=ck["head"]["bias"].clone().float();del ck
 model=Count();opt=torch.optim.AdamW(model.parameters(),lr=1e-3);before={k:t.clone() for k,t in model.state_dict().items()};losses=[];ratios=[]
 # Duration prior blended with transcript-derived target (training only); no labels at inference.
 for i,x in enumerate(rows):
  guard(r);row=x["row"];rec=fr[row["index"]];fp=old/"fit-features"/f'{row["index"]:04d}.pt';assert sha(fp)==rec["feature_sha"];f=torch.load(fp,map_location="cpu",weights_only=True)["f"].float();n=f.shape[1]
  nb=1-F.linear(f,w,b).softmax(-1)[...,:1];target=max(.15,min(.85,.5*.52+.5*2*len(row["ref"])/n));alpha=model(f,nb);loss=F.smooth_l1_loss(alpha.mean(),alpha.new_tensor(target),beta=.1)
  opt.zero_grad();loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());opt.step();losses.append(float(loss.detach()));ratios.append(float(alpha.detach().mean()))
  if (i+1)%64==0:print("COUNT",i+1,len(rows),sum(losses[-64:])/64,flush=True)
 assert any(not torch.equal(t,before[k]) for k,t in model.state_dict().items())
 cfg=dict(state="verified",fit_sha=sha(fm),spec_sha=sha(spec),visual_sha=sha(v),steps=1024,ids=[x["row"]["index"] for x in rows],speakers=len({x["row"]["id"].split("_")[0] for x in rows}),seed=630127,target="clip(0.5*0.52+0.5*2*reference_chars/frames,0.15,0.85)",first_loss=sum(losses[:64])/64,last_loss=sum(losses[-64:])/64,ratio_min=min(ratios),ratio_max=max(ratios))
 save_checkpoint(dict(config=cfg,count=model.state_dict()),r/"count.pt");write(r/"count-verified.json",dict(**cfg,checkpoint_sha=sha(r/"count.pt")));print("COUNT COMPLETE",flush=True)
if __name__=="__main__":main()
