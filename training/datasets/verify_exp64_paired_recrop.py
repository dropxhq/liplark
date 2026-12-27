"""Independently check completed paired recrops before defining a training cohort."""
import argparse, collections, hashlib, json, pathlib, zipfile, zlib
import numpy as np
from training.datasets.index_chineselips_raw_train import SplitReader
from training.datasets.download_chineselips_raw_train import SIZE
from training.datasets.select_raw_face_train_ranges import sha, atomic

def load(p): return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    a=p.parse_args(); d,r=a.data,a.run
    sel=load(r/"selection.json"); s=load(r/"summary.json")
    assert s["state"]=="complete" and s["selection_sha"]==sha(r/"selection.json")
    assert len(s["samples"])==s["requested_pairs"] and len(s["samples"])<=len(sel["rows"])
    idx_path=d/"raw-train-20261227/fit-face-local-index.json"
    assert sel["index_sha"]==sha(idx_path)
    m=load(idx_path); idx={x["id"]:x for x in m["samples"]}
    reader=SplitReader([idx_path.parent/x["name"] for x in m["verified_volumes"]],SIZE)
    counts=collections.Counter(); eligible=[]; rejects=[]; frames=0
    try:
        with zipfile.ZipFile(d/"processed_train.zip") as z:
            for n,(row, expected) in enumerate(zip(s["samples"],sel["rows"])):
                assert row["id"]==expected["id"] and row["speaker"]==expected["speaker"]
                x=idx[row["id"]]
                assert row["text_sha"]==expected["text_sha"] and row["raw_text_sha"]==expected["raw_text_sha"]==x["text_sha"]
                assert sha(r/(row["id"]+".npz"))==row["npz_sha"] and row["official_sha"]==expected["official_sha"]
                raw=reader.read(x["payload_offset"],x["compressed_bytes"])
                raw=raw if x["method"]==0 else zlib.decompress(raw,-15)
                assert len(raw)==x["bytes"] and zlib.crc32(raw)&0xffffffff==int(x["crc32"],16) and hashlib.sha256(raw).hexdigest()==row["raw_sha"]
                assert hashlib.sha256(z.read(f"processed_train/{row['id']}.mp4")).hexdigest()==row["official_sha"]
                # The first 59 rows used the earlier strict raw 30Hz preflight.
                rate=row.get("raw_frame_rate",30); assert rate in (25,30)
                assert row.get("official_frame_rate",25)==25 and row["official_source_frames"]==expected["official_frames"]
                with np.load(r/(row["id"]+".npz"),allow_pickle=False) as v:
                    ticks=v["ticks"]; valid=v["raw_valid"]; N=len(ticks)
                    assert N==row["paired_frames"] and v["raw"].shape==v["official"].shape==(N,88,88)
                    assert v["raw"].dtype==v["official"].dtype==np.uint8 and valid.shape==(N,) and valid.dtype==bool
                    assert np.allclose(ticks,np.arange(N)/25,atol=1e-8,rtol=0)
                    assert np.allclose(v["official_times"],ticks,atol=1.1e-6,rtol=0)
                    offset=v["raw_times"]-ticks
                    assert np.all(offset>=-1e-6) and np.all(offset<1/rate+1e-6) and np.all(v["raw"][~valid]==0)
                    gap=max((len(x) for x in np.split(np.flatnonzero(~valid),np.where(np.diff(np.flatnonzero(~valid))!=1)[0]+1)),default=0)
                    assert int(valid.sum())==row["raw_valid"] and gap==row["max_missing_run"]
                    tracking=bool(valid.mean()>=.95 and gap<=5)
                    assert tracking==row["eligible"]
                coverage=(N/25)/max(row["official_source_frames"]/25,row["raw_source_frames"]/rate)
                counts[f"raw_{rate}fps"]+=1
                if not tracking:counts["tracking_reject"]+=1
                if coverage<.95:counts["duration_reject"]+=1
                if tracking and coverage>=.95:
                    eligible.append(row["id"]); frames+=N
                else: rejects.append(dict(id=row["id"],speaker=row["speaker"],tracking=tracking,duration_coverage=coverage,raw_rate=rate))
    finally:reader.close()
    out=dict(state="verified",selection_sha=s["selection_sha"],summary_sha=sha(r/"summary.json"),pairs=len(s["samples"]),counts=dict(counts),eligible=len(eligible),eligible_ids=eligible,eligible_speakers=len({idx[i]["speaker"] for i in eligible}),eligible_frames=frames,rejected=rejects,rule="tracking>=95%, max gap<=5, paired observed duration >=95% of each source; not proof of semantic synchronization")
    atomic(r/"paired-verified-summary.json",out);print(json.dumps({k:v for k,v in out.items() if k not in ("eligible_ids","rejected")}))
if __name__=="__main__":main()
