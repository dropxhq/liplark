"""Verify all Exp53 pixel caches and fixed mask/time/split provenance before training."""
import argparse,collections,json,os,pathlib,zipfile
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    r=a.run;p=r.parent;s=json.loads((r/"summary.json").read_text());assert s["state"]=="complete"
    c=p/"scale-recrop-ctc-20261226/manifest.json";fit=p/"range-scale-20261226/combined-fit-manifest.json";e=p/"scale-fit-recrops-20261226/eligible-fit-manifest.json"
    assert sha(c)==s["config"]["ctc_sha"]=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f";assert sha(fit)==s["config"]["fit_sha"] and sha(e)==s["config"]["eligible_sha"]
    m=json.loads(c.read_text());train={x["id"]:x for x in json.loads(e.read_text())["rows"]};dev={x["id"]:x for x in m["dev"]}
    expected=set(train)|set(dev);rows={x["id"]:x for x in s["samples"]};assert len(rows)==len(s["samples"])==len(expected) and set(rows)==expected=={x.stem for x in r.glob("*.npz")}
    mask=s["config"]["mask"];assert mask==[20,32,76,72];mx0,my0,mx1,my1=mask
    counts=collections.defaultdict(lambda:dict(clips=0,frames=0,valid=0,full=0,eligible=0,speakers=set(),eligible_speakers=set()));selected=[]
    for j,(i,x) in enumerate(rows.items()):
        if j%16==0:guard(r)
        isfit=i in train;assert x["split"]==("fit" if isfit else "dev") and x["speaker"]==(train if isfit else dev)[i]["speaker"]
        mp=(p/("scale-fit-recrops-20261226" if isfit else "crop-parity-fixed647-20261225"))/(i+".npz");assert sha(mp)==x["mouth_sha"];path=r/(i+".npz");assert sha(path)==x["pixel_sha"]
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
        with np.load(mp,allow_pickle=False) as m:
            mt=m["raw_times"];mv=m["raw_valid"]
        with np.load(path,allow_pickle=False) as z:
            n=x["frames"];v=z["valid"];a=z["pixels"];assert a.shape==(n,96,96) and a.dtype==np.uint8 and v.shape==(n,) and v.dtype==np.bool_ and len(mt)==n and np.allclose(z["times"],mt)
            assert np.all(~v|mv) and np.all(a[~v]==0) and np.all(a[:,my0:my1,mx0:mx1]==0) and int(v.sum())==x["valid"]
            g=counts[x["split"]];g["clips"]+=1;g["frames"]+=n;g["valid"]+=int(v.sum());g["full"]+=int(v.all());g["speakers"].add(x["speaker"])
            # Predetermined training selection on tracking only; evaluation keeps every dev clip.
            if isfit and v.mean()>=.98:
                g["eligible"]+=1;g["eligible_speakers"].add(x["speaker"]);selected.append(x)
    for k,g in counts.items():
        g["coverage"]=g["valid"]/g["frames"];g["speakers"]=len(g["speakers"]);g["eligible_speakers"]=len(g["eligible_speakers"])
    out=dict(state="verified",summary_sha=sha(r/"summary.json"),counts=dict(counts),rule="fit pixel tracking>=98%; no dev filtering; missing second-stream zero plus explicit mask")
    (r/"eligible-pixel-manifest.json").write_text(json.dumps(dict(config=out,rows=selected),indent=2));out["eligible_sha"]=sha(r/"eligible-pixel-manifest.json");(r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
