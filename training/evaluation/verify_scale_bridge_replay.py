"""Independent Exp58 exact reference and artifact audit."""
import argparse,collections,hashlib,json,os,pathlib,statistics
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose
from training.evaluation.scale_bridge_replay import EXPANDED
from training.experiments.projector_copy_teacher import MODEL
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    r=a.run;assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(r,True);assert json.loads((r/"status.json").read_text())["state"]=="complete"
    root=a.data/"qwen-asr-vision";mf=root/"ctc-prefix-fusion-20261224/manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271";m=json.loads(mf.read_text());pr=m["provenance"]
    src=r.parent/"crop-parity-fixed647-20261225";fm=src/"recrop-feature-manifest.json";fmh=sha(fm);assert fmh=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
    qdir=root/"balanced-scale-8192-20261223";assert sha(qdir/"control_final.pt")==pr["bridge_sha"] and sha(qdir/"expanded_final.pt")==EXPANDED and sha(root/"model/model.safetensors")==MODEL
    fr={q["index"]:q for q in json.loads(fm.read_text())["rows"]};pilot=set(choose(m["rows"]));rows={x["index"]:x for x in m["rows"] if a.full or x["index"] in pilot};files={int(f.stem):f for f in (r/"results").glob("*.json")};assert set(files)==set(rows)
    cfg=dict(manifest_sha=mh,feature_sha=fmh,control_sha=pr["bridge_sha"],expanded_sha=EXPANDED,model_sha=MODEL,beta=.3,width=4,k=16,max_decode=96)
    vals={"control":{},"expanded":{}}
    for i,f in files.items():
        o=json.loads(f.read_text());row=rows[i];bp=src/"qwen-recrop-results"/f"{i:04d}.json";base=json.loads(bp.read_text())
        assert o["config"]==cfg and o["index"]==i and o["id"]==row["id"] and o["condition"]==row["condition"] and o["ref_n"]==len(row["ref"]) and o["baseline_sha"]==sha(bp) and o["feature_sha"]==fr[i]["feature_sha"]==sha(src/"recrop-features"/f"{i:04d}.pt")
        assert not differences(o["control"],base["output"]) and base["ref_sha"]==hashlib.sha256(row["ref"].encode()).hexdigest()
        for key in ("control","output"):assert o[key]["edits"]==edit_distance(row["ref"],o[key]["pred"])
        vals["control"][i]=o["control"];vals["expanded"][i]=o["output"]
    scores={}
    for label,v in vals.items():
        agg=collections.defaultdict(lambda:[0,0]);groups={}
        for k in ("real","shuffled","still"):
            ids=[i for i,x in rows.items() if x["condition"]==k];chars=sum(len(rows[i]["ref"]) for i in ids);ed=sum(v[i]["edits"] for i in ids)
            groups[k]=dict(n=len(ids),edits=ed,chars=chars,cer=100*ed/chars if chars else None,unfinished=sum(not v[i]["finished"] for i in ids),nonempty=sum(bool(v[i]["pred"]) for i in ids),median_s=statistics.median(v[i]["seconds"] for i in ids))
            if k=="real":
                for i in ids:
                    s=rows[i]["id"].split("_")[0];agg[s][0]+=v[i]["edits"];agg[s][1]+=len(rows[i]["ref"])
        assert len(agg)==11 and groups["real"]["chars"]==(19730 if a.full else 1262);scores[label]=dict(groups=groups,speakers=dict(agg))
    assert scores["control"]["groups"]["real"]["edits"]==(10575 if a.full else 654)
    x,y=scores["control"],scores["expanded"];sp=sorted(x["speakers"]);d=np.array([x["speakers"][s][0]-y["speakers"][s][0] for s in sp]);n=np.array([x["speakers"][s][1] for s in sp]);idx=np.random.default_rng(580127).integers(0,len(sp),(10000,len(sp)));ds=[vals["control"][i]["edits"]-vals["expanded"][i]["edits"] for i,q in rows.items() if q["condition"]=="real"]
    gain=dict(pp=float(100*d.sum()/n.sum()),ci=np.quantile(100*d[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist(),improved=sum(z>0 for z in ds),worse=sum(z<0 for z in ds),same=sum(z==0 for z in ds))
    candidate=gain["pp"]>=2 and y["groups"]["real"]["unfinished"]<=x["groups"]["real"]["unfinished"] and y["groups"]["still"]["nonempty"]==0
    out=dict(state="verified",full=a.full,config=cfg,scores=scores,gain=gain,candidate=bool(candidate))
    (r/("full-verified-summary.json" if a.full else "verified-summary.json")).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
