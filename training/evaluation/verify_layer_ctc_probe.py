"""Independent Exp54 verification for equal-budget layer probes."""
import argparse,collections,hashlib,json,os,pathlib
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    r=a.run;assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(r,True)
    assert json.loads((r/"status.json").read_text())["state"]=="complete"
    mf=r/"manifest.json";m=json.loads(mf.read_text());base=r.parent/"scale-recrop-ctc-20261226/manifest.json"
    assert sha(base)==m["base_sha"]=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f"
    b=json.loads(base.read_text());assert m["train"]==b["train"] and m["dev"]==b["dev"] and m["steps"]==len(m["train"])*m["epochs"]==2628
    assert not {x["speaker"] for x in m["train"]}&{x["speaker"] for x in m["dev"]}
    import torch
    torch.set_num_threads(2)
    ck=r/"final.pt";s=torch.load(ck,weights_only=True,map_location="cpu");cfg=s["config"];keys=("L4","L8","L12","native")
    assert s["n"]==cfg["steps"]==m["steps"] and cfg["manifest"]==sha(mf) and cfg["layers"]==m["layers"]==list(keys[:3])
    manifest=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(manifest)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";meta=json.loads(manifest.read_text());refs={x["index"]:x["ref"] for x in meta["rows"]}
    vocab=len(meta["chars"])
    assert set(s["heads"])=={f"{k}.1.{t}" for k in keys[:3] for t in ("weight","bias")}
    assert all(s["heads"][f"{k}.1.weight"].shape==(vocab,768) and s["heads"][f"{k}.1.bias"].shape==(vocab,) for k in keys[:3])
    assert cfg["params_per_head"]==vocab*769 and all(torch.isfinite(t).all() for t in s["heads"].values());del s
    dev={x["index"]:x for x in m["dev"]};files={int(f.stem):f for f in (r/"dev").glob("*.json")};assert set(files)==set(dev) and len(dev)==553
    agg={k:collections.defaultdict(lambda:[0,0]) for k in keys};static={k:0 for k in keys};exact=static.copy();edits={k:{} for k in keys}
    for i,f in files.items():
        row=json.loads(f.read_text());x=dev[i];t=refs[i];assert row["config"]==cfg and row["ref_sha"]==hashlib.sha256(t.encode()).hexdigest()==x["ref_sha"] and row["ref_chars"]==len(t)==x["ref_chars"] and row["speaker"]==x["speaker"] and row["condition"]==x["condition"];assert set(row["pred"])==set(row["edits"])==set(keys) and row["pred"]["native"]==x["historical_ctc"]
        for k in keys:
            e=edit_distance(t,row["pred"][k]);assert e==row["edits"][k];edits[k][i]=e
            if x["condition"]=="real":
                agg[k][x["speaker"]][0]+=e;agg[k][x["speaker"]][1]+=len(t);exact[k]+=int(e==0)
            else:static[k]+=int(bool(row["pred"][k]))
    scores={}
    for k,x in agg.items():
        e=sum(v[0] for v in x.values());n=sum(v[1] for v in x.values());assert n==19730 and len(x)==11
        scores[k]=dict(edits=e,chars=n,cer=100*e/n,macro_cer=float(np.mean([100*a/b for a,b in x.values()])),static_nonempty=static[k],static_n=58,exact=exact[k],speakers=dict(x))
    assert scores["native"]["edits"]==11596 and static["native"]==0
    def gain(k):
        x,y=scores["L12"],scores[k];sp=sorted(x["speakers"]);d=np.array([x["speakers"][s][0]-y["speakers"][s][0] for s in sp]);n=np.array([x["speakers"][s][1] for s in sp]);idx=np.random.default_rng(540127).integers(0,len(sp),(10000,len(sp)))
        real=[i for i in dev if dev[i]["condition"]=="real"];diff=[edits["L12"][i]-edits[k][i] for i in real]
        return dict(pp=x["cer"]-y["cer"],ci=np.quantile(100*d[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist(),improved=sum(z>0 for z in diff),worse=sum(z<0 for z in diff),same=sum(z==0 for z in diff))
    comparisons={k:gain(k) for k in keys[:2]};out=dict(state="verified",manifest_sha=sha(mf),checkpoint_sha=sha(ck),config=cfg,scores=scores,comparisons=comparisons,diagnostic_candidates=[k for k,v in comparisons.items() if v["pp"]>=2 and v["ci"][0]>0 and static[k]<=static["L12"]])
    (r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
