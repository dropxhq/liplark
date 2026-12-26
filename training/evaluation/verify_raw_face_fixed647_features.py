"""Independent CPU verification of Exp39 frozen features before Qwen inference."""
import argparse,json,pathlib,hashlib,os,collections
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance

def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 import torch
 torch.set_num_threads(2);torch.set_num_interop_threads(1);assert os.getpriority(os.PRIO_PROCESS,0)>=15
 run=a.run;guard(run,True);root=a.data/"qwen-asr-vision"
 src=root/"ctc-prefix-fusion-20261224/manifest.json";mh=sha(src);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
 m=json.loads(src.read_text());pro=m["provenance"];fm=run/"recrop-feature-manifest.json";f=json.loads(fm.read_text());conf=f["config"];assert conf["pair_manifest_sha"]==sha(run/"pair-manifest.json") and conf["source_manifest_sha"]==mh and conf["native_sha"]==pro["native_checkpoint_sha"] and conf["enhanced_sha"]==pro["enhanced_checkpoint_sha"] and conf["permutation_seed"]==20261222
 audit=json.loads((run/"official-feature-smoke.json").read_text());assert audit["config"]==conf and {x["index"] for x in audit["audit"]}==set(m["smoke"]) and all(x["ctc_matches"] for x in audit["audit"])
 rows={x["index"]:x for x in f["rows"]};assert len(rows)==len(f["rows"])==len(m["rows"])==647 and set(rows)=={x["index"] for x in m["rows"]}
 recs={x["id"]:x for x in json.loads((run/"summary.json").read_text())["samples"]};assert len(recs)==495
 assert {x.stem for x in (run/"recrop-features").glob("*.pt")}=={f'{x:04d}' for x in rows}=={x.stem for x in (run/"recrop-features").glob("*.json")}
 metrics={}
 for j,r in enumerate(m["rows"]):
  if j%24==0:guard(run)
  k=r["index"];meta=rows[k];stem=f"{k:04d}";source_id=r["id"].removesuffix("-still");path=run/"recrop-features"/(stem+".pt")
  assert meta==json.loads((run/"recrop-features"/(stem+".json")).read_text()) and meta["config"]==conf and meta["feature_sha"]==sha(path)
  assert (meta["id"],meta["tag"],meta["condition"])==(r["id"],r["tag"],r["condition"])
  if source_id in recs:
   s=recs[source_id];assert meta["source_sha"]==s["npz_sha256"];assert meta["frames"]==(75 if r["condition"]=="still" else s["raw_frames"])
  else:
   assert source_id in ("still_01","still_02","still_03") and meta["source_sha"]==r["feature_sha"] and meta["missing"]==0
  t=torch.load(path,map_location="cpu",weights_only=True);assert t["index"]==k and t["source_sha"]==meta["source_sha"] and t["config"]==conf and t["frames"]==meta["frames"] and t["f"].shape==(1,meta["frames"],768) and torch.isfinite(t["f"]).all()
  if source_id not in recs:
   old=root/"warm2a-logit-kd-20261223/enhanced_features"/(stem+".pt");assert sha(old)==r["feature_sha"] and torch.equal(t["f"],torch.load(old,map_location="cpu",weights_only=True)["f"])
  stat=metrics.setdefault(r["condition"],dict(clips=0,chars=0,official_edits=0,recrop_edits=0,official_nonempty=0,recrop_nonempty=0,missing=0))
  stat["clips"]+=1;stat["chars"]+=len(r["ref"]);stat["official_edits"]+=edit_distance(r["ref"],r["ctc_pred"]);stat["recrop_edits"]+=edit_distance(r["ref"],meta["ctc_pred"]);stat["official_nonempty"]+=bool(r["ctc_pred"]);stat["recrop_nonempty"]+=bool(meta["ctc_pred"]);stat["missing"]+=meta["missing"]
 assert [metrics[k]["clips"] for k in ("real","shuffled","still")]==[495,88,64] and metrics["real"]["chars"]==19730
 out=dict(state="verified",feature_manifest_sha=sha(fm),source_manifest_sha=mh,feature_count=647,official_smoke_count=15,official_smoke_max_abs_error=max(x["max_abs_error"] for x in audit["audit"]),metrics=metrics)
 (run/"feature-verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
