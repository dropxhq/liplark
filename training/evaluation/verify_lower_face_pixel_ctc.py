"""Independent paired CTC score verifier for Exp53, including zero and temporal shuffle."""
import argparse,collections,hashlib,json,os,pathlib
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True);r=a.run
    assert json.loads((r/"status.json").read_text())["state"]=="complete";mf=r/"manifest.json";m=json.loads(mf.read_text())
    assert m["base_manifest_sha"]=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f"
    pix=r.parent/"lower-face-pixels-20261226";v=json.loads((pix/"verified-summary.json").read_text());assert sha(pix/"summary.json")==m["pixel_summary_sha"]==v["summary_sha"] and sha(pix/"eligible-pixel-manifest.json")==m["eligible_sha"]==v["eligible_sha"]
    refm=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(refm)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";refs={x["index"]:x["ref"] for x in json.loads(refm.read_text())["rows"]}
    dev={x["index"]:x for x in m["dev"]};assert len(dev)==553 and sum(x["ref_chars"] for x in dev.values())==19730
    assert not {x["speaker"] for x in m["train"]}&{x["speaker"] for x in dev.values()} and len({x["id"] for x in m["train"] if x["condition"]=="real"})==m["steps"]
    import torch
    torch.set_num_threads(2)
    scores={};details={};configs={}
    for arm in "AB":
        ckpath=r/f"{arm}-final.pt";ck=torch.load(ckpath,weights_only=True,map_location="cpu");cfg=ck["config"];assert ck["n"]==m["steps"] and cfg["arm"]==arm and cfg["manifest"]==sha(mf);assert sum(t.numel() for t in ck["branch"].values())==cfg["params"] and all(torch.isfinite(t).all() for t in ck["branch"].values());del ck
        configs[arm]={k:v for k,v in cfg.items() if k!="arm"}
        d=r/f"{arm}-dev";files={int(p.stem):p for p in d.glob("*.json")};assert set(files)==set(dev);keys=("aligned","zero","shuffle") if arm=="B" else ("aligned","zero")
        for key in keys:
            err=collections.defaultdict(lambda:[0,0]);static=exact=0;details[(arm,key)]={}
            for k,file in files.items():
                o=json.loads(file.read_text());x=dev[k];ref=refs[k];h=hashlib.sha256(ref.encode()).hexdigest()
                assert o["config"]==cfg and o["condition"]==x["condition"] and o["speaker"]==x["speaker"] and o["ref_sha"]==x["ref_sha"]==h and o["ref_chars"]==len(ref)==x["ref_chars"] and set(o["pred"])==set(keys)==set(o["edits"])
                pred=o["pred"][key];ed=edit_distance(ref,pred);assert ed==o["edits"][key] and o["pred"]["zero"]==x["historical_ctc"];details[(arm,key)][k]=ed
                if x["condition"]=="real":err[x["speaker"]][0]+=ed;err[x["speaker"]][1]+=len(ref);exact+=int(ed==0)
                else:assert len(set(o["pred"].values()))==1;static+=int(bool(pred))
            en=sum(x[0] for x in err.values());n=sum(x[1] for x in err.values());assert n==19730 and len(err)==11
            scores[arm+"_"+key]=dict(edits=en,cer=en/n*100,chars=n,static_nonempty=static,static_n=58,exact=exact,macro_cer=float(np.mean([100*e/n for e,n in err.values()])),speakers=dict(err),checkpoint_sha=sha(ckpath))
        guard(r)
    assert configs["A"]==configs["B"] and details[("A","zero")]==details[("B","zero")]
    def gain(a,b):
        x,y=scores[a],scores[b];keys=sorted(x["speakers"]);ds=np.array([x["speakers"][k][0]-y["speakers"][k][0] for k in keys]);ns=np.array([x["speakers"][k][1] for k in keys]);idx=np.random.default_rng(530127).integers(0,len(keys),(10000,len(keys)));return dict(pp=x["cer"]-y["cer"],ci=np.quantile(100*ds[idx].sum(1)/ns[idx].sum(1),[.025,.975]).tolist())
    comparisons=dict(B_vs_A=gain("A_aligned","B_aligned"),B_vs_zero=gain("B_zero","B_aligned"),B_vs_shuffle=gain("B_shuffle","B_aligned"))
    out=dict(state="verified",manifest_sha=sha(mf),scores=scores,comparisons=comparisons,candidate=all(comparisons[k]["pp"]>=2 for k in ("B_vs_A","B_vs_zero")) and comparisons["B_vs_shuffle"]["pp"]>0 and scores["B_aligned"]["static_nonempty"]==0)
    (r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
