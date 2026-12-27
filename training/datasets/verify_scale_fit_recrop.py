"""Verify every paired Exp52 crop, preserving missing-frame masks and fit-only provenance."""
import argparse,collections,hashlib,json,os,pathlib,zipfile
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    pool=a.run.parent/"range-scale-20261226";mf=pool/"combined-fit-manifest.json";v=json.loads((pool/"verified-summary.json").read_text());assert v["state"]=="verified" and sha(mf)==v["combined_manifest_sha"]
    m=json.loads(mf.read_text());s=json.loads((a.run/"summary.json").read_text());assert s["state"]=="complete" and s["config"]["source_manifest_sha"]==sha(mf)
    ids={x["id"]:x for x in m["rows"]};res={x["id"]:x for x in s["samples"]}
    assert len(ids)==len(res)==len(s["samples"])==len(m["rows"])==v["clips"] and set(ids)==set(res)=={p.stem for p in a.run.glob("*.npz")}
    sp=a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";assert sha(sp)==s["config"]["split_sha"]==v["source_manifest_sha"]
    split=json.loads(sp.read_text())["split_speakers"];fit=set(split["fit"]);assert not fit&set(split["dev"]+split["locked"])
    total=valid=full=0;counts=collections.Counter();quality=collections.Counter();eligible=[];deltas=[]
    for j,(i,r) in enumerate(res.items()):
        if j%16==0:guard(a.run)
        x=ids[i];assert r["speaker"]==x["speaker"] in fit and r["source_sha"]==x["sha256"] and r["text_sha"]==x["text_sha"]
        path=a.run/(i+".npz");assert sha(path)==r["npz_sha256"]
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
        with np.load(path,allow_pickle=False) as z:
            n,q=r["raw_frames"],r["official_frames"];rv=z["raw_valid"]
            assert n>0 and q>0 and rv.shape==(n,) and rv.dtype==np.bool_
            assert z["raw"].shape==(n,88,88) and z["official"].shape==(q,88,88) and z["raw"].dtype==z["official"].dtype==np.uint8
            assert np.all(z["raw"][~rv]==0) and int(rv.sum())==r["raw_valid"]
            assert np.allclose(z["raw_ticks"],np.arange(n)/25) and np.allclose(z["official_ticks"],np.arange(q)/25)
            assert np.all(np.diff(z["raw_times"])>0) and np.all(z["raw_times"]+1e-6>=z["raw_ticks"]) and np.all(z["raw_times"]-z["raw_ticks"]<1/30+1e-6)
            d=float(r["duration_delta_s"]);assert np.isfinite(d);deltas.append(d)
            total+=n;valid+=int(rv.sum());full+=int(rv.all());counts[r["speaker"]]+=1
            # Identical selection for both arms, before any model evaluation.
            if rv.mean()>=.98 and abs(d)<=.15:
                quality[r["speaker"]]+=1;eligible.append(dict(**r,pool=x["pool"]))
    out=dict(state="verified",source_manifest_sha=sha(mf),summary_sha=sha(a.run/"summary.json"),clips=len(ids),speakers=len(counts),counts=dict(counts),total_frames=total,valid_frames=valid,tracking_coverage=valid/total,full_tracking_clips=full,eligible_clips=len(eligible),eligible_speakers=len(quality),eligible_counts=dict(quality),eligibility_rule="raw tracking >=98%, absolute duration delta <=150ms; shared in both arms",duration_delta_quantiles_s=np.quantile(deltas,[0,.05,.5,.95,1]).tolist())
    (a.run/"eligible-fit-manifest.json").write_text(json.dumps(dict(config=out,rows=eligible),indent=2));out["eligible_manifest_sha"]=sha(a.run/"eligible-fit-manifest.json")
    (a.run/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
