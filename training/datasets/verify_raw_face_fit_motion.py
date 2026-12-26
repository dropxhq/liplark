"""Independent check of fit-only training crop/motion fixtures."""
import argparse,json,pathlib,zipfile,hashlib,collections,os
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15
    pool=a.data/"raw-face-20261225/range-fit-20261225";m=json.loads((pool/"manifest.json").read_text());s=json.loads((a.run/"summary.json").read_text());assert s["state"]=="complete"
    assert sha(pool/"manifest.json")==s["config"]["source_manifest_sha"]=="5681205005f88431d011ec7041bfd2f7e3335f866414d631a1a491e672efde3b"
    ids={r["id"]:r for r in m["samples"]};res={r["id"]:r for r in s["samples"]};assert len(ids)==len(res)==len(s["samples"])==117 and set(ids)==set(res)=={p.stem for p in a.run.glob("*.npz")}
    split= a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";assert sha(split)==s["config"]["split_sha"]
    sp=json.loads(split.read_text())["split_speakers"];speakers=collections.Counter();total=mouth=motion=full=0
    for j,(i,r) in enumerate(res.items()):
        if j%16==0:guard(a.run)
        assert r["speaker"]==ids[i]["speaker"] and r["speaker"] in sp["fit"] and r["speaker"] not in set(sp["dev"])|set(sp["locked"])
        assert r["source_sha"]==ids[i]["sha256"] and r["text_sha"]==ids[i]["text_sha"]
        path=a.run/(i+".npz");assert sha(path)==r["npz_sha256"]
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
        with np.load(path,allow_pickle=False) as z:
            n=r["raw_frames"];q=r["official_frames"];mv=z["motion_valid"];rv=z["raw_valid"]
            assert z["raw"].shape==(n,88,88) and z["official"].shape==(q,88,88) and z["motion"].shape==(n,64)
            assert np.isfinite(z["motion"]).all() and np.all(z["motion"][~mv]==0) and np.all(z["raw"][~rv]==0) and np.all(~mv|rv)
            assert int(mv.sum())==r["motion_valid"] and int(rv.sum())==r["raw_valid"]
            assert np.allclose(z["raw_ticks"],np.arange(n)/25) and np.allclose(z["official_ticks"],np.arange(q)/25)
            assert np.all(z["raw_times"]+1e-6>=z["raw_ticks"]) and np.all(z["raw_times"]-z["raw_ticks"]<1/30+1e-6)
            first=np.flatnonzero(mv)
            if len(first):assert np.all(z["motion"][first[0]]==0)
            total+=n;mouth+=int(rv.sum());motion+=int(mv.sum());full+=int(mv.all());speakers[r["speaker"]]+=1
    o=dict(state="verified",source_manifest_sha=s["config"]["source_manifest_sha"],summary_sha=sha(a.run/"summary.json"),clips=117,speakers=len(speakers),counts=dict(speakers),total=total,mouth_valid=mouth,motion_valid=motion,mouth_coverage=mouth/total,motion_coverage=motion/total,full_motion_clips=full)
    (a.run/"verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
if __name__=="__main__":main()
