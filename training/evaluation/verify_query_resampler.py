"""Independent pilot comparison: prior direct bridge control vs matched local/global query resamplers."""
import argparse,collections,hashlib,json,os,pathlib,statistics,math
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    r=a.run;assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(r,True)
    assert json.loads((r/"status.json").read_text())["state"]=="complete"
    src=r.parent/"crop-parity-fixed647-20261225";fm=src/"recrop-feature-manifest.json";assert sha(fm)=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3";fr={q["index"]:q for q in json.loads(fm.read_text())["rows"]}
    mf=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(mf)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pilot=choose(m["rows"]);rows={x["index"]:x for x in m["rows"] if x["index"] in pilot}
    prev=r.parent/"teacher-confidence-20261226";vs=prev/"verified-summary.json";ver=json.loads(vs.read_text());assert ver["state"]=="verified" and ver["scores"]["A"]["groups"]["real"]["edits"]==642;assert sha(prev/"audit.json")==ver["audit_sha"]
    import torch
    torch.set_num_threads(2);vals={};configs={};measures={};checkpoints={}
    for arm in "ALG":
        folder=prev if arm=="A" else r;ck=folder/f"{arm}-final.pt";csha=sha(ck);checkpoints[arm]=csha;d=torch.load(ck,map_location="cpu",weights_only=True);cfg=d["config"]
        assert cfg["arm"]==arm and cfg["audit_sha"]==ver["audit_sha"] and cfg["train_manifest_sha"]=="3d4a2890c229b296b059bbd5bbcb1e2027d4ce0319bad6d3cdd75944ae02b4c6" and cfg["pilot"]==pilot and d["n"]==cfg["train_steps"]==1088
        assert cfg["bridge_sha"]==m["provenance"]["bridge_sha"] and cfg["seed"]==550126 and cfg["lr"]==2e-5 and cfg["kd"]==.3
        if arm=="A":assert cfg["confidence"]=="uniform"
        else:
            assert cfg["resampler"]==("local-pm16" if arm=="L" else "full-memory") and cfg["resampler_seed"]==560126 and cfg["resampler_params"]==131072 and cfg["kd_weighting"]=="uniform"
            assert torch.count_nonzero(d["bridge"]["resample.query.weight"])>0
        assert sum(t.numel() for t in d["bridge"].values())==(3285888 if arm=="A" else 3416960)
        h=hashlib.sha256()
        for k,v in d["bridge"].items():assert torch.isfinite(v).all();h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
        assert h.hexdigest()==d["bridge_weight_sha"];del d
        configs[arm]={k:v for k,v in cfg.items() if k not in ("arm","confidence","resampler","resampler_seed","resampler_params","kd_weighting")};files={int(f.stem):f for f in (folder/f"{arm}-dev").glob("*.json")};assert set(files)==set(rows)
        measures[arm]=[]
        for i,f in files.items():
            o=json.loads(f.read_text());row=rows[i];bp=src/"qwen-recrop-results"/f"{i:04d}.json";base=json.loads(bp.read_text())
            assert o["config"]==cfg and o["checkpoint_sha"]==csha and o["id"]==row["id"] and o["condition"]==row["condition"] and o["ref_n"]==len(row["ref"]) and o["baseline_sha"]==sha(bp) and o["feature_sha"]==fr[i]["feature_sha"]
            assert not differences(o["control"],base["output"]) and base["ref_sha"]==hashlib.sha256(row["ref"].encode()).hexdigest()
            for name in (("control","output") if arm=="A" else ("control","output","disabled")):assert o[name]["edits"]==edit_distance(row["ref"],o[name]["pred"])
            vals.setdefault("historical",{})[i]=base["output"];vals.setdefault(arm,{})[i]=o["output"]
            if arm!="A":
                v=o["resampler_metrics"];assert set(v)=={"far_mass","far_base","relative_delta"} and all(math.isfinite(x) and x>=0 for x in v.values()) and v["far_mass"]<=1.00001 and v["far_base"]<=1.00001
                if arm=="L":assert v["far_mass"]==0 and v["far_base"]==0
                if row["condition"]=="real":measures[arm].append(v)
                vals.setdefault(arm+"_disabled",{})[i]=o["disabled"]
    assert configs["A"]==configs["L"]==configs["G"]
    scores={}
    for label,v in vals.items():
        agg=collections.defaultdict(lambda:[0,0]);groups={}
        for k in ("real","shuffled","still"):
            ids=[i for i,x in rows.items() if x["condition"]==k];char=sum(len(rows[i]["ref"]) for i in ids);ed=sum(v[i]["edits"] for i in ids)
            groups[k]=dict(n=len(ids),edits=ed,chars=char,cer=100*ed/char if char else None,unfinished=sum(not v[i]["finished"] for i in ids),nonempty=sum(bool(v[i]["pred"]) for i in ids),median_s=statistics.median(v[i]["seconds"] for i in ids))
            if k=="real":
                for i in ids:
                    s=rows[i]["id"].split("_")[0];agg[s][0]+=v[i]["edits"];agg[s][1]+=len(rows[i]["ref"])
        assert len(agg)==11 and groups["real"]["chars"]==1262;scores[label]=dict(groups=groups,speakers=dict(agg))
    assert scores["historical"]["groups"]["real"]["edits"]==654 and scores["A"]["groups"]["real"]["edits"]==642
    def gain(a,b):
        x,y=scores[a],scores[b];sp=sorted(x["speakers"]);d=np.array([x["speakers"][s][0]-y["speakers"][s][0] for s in sp]);n=np.array([x["speakers"][s][1] for s in sp]);idx=np.random.default_rng(560127).integers(0,len(sp),(10000,len(sp)));ds=[vals[a][i]["edits"]-vals[b][i]["edits"] for i,q in rows.items() if q["condition"]=="real"]
        return dict(pp=float(100*d.sum()/n.sum()),ci=np.quantile(100*d[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist(),improved=sum(z>0 for z in ds),worse=sum(z<0 for z in ds),same=sum(z==0 for z in ds))
    comparisons={f"{b}_vs_{a}":gain(a,b) for a,b in [("historical","L"),("historical","G"),("A","L"),("A","G"),("L","G"),("L_disabled","L"),("G_disabled","G")]}
    def safe(k):return scores[k]["groups"]["real"]["unfinished"]==0 and scores[k]["groups"]["still"]["nonempty"]==0
    out=dict(state="verified",prior_summary_sha=sha(vs),checkpoints=checkpoints,scores=scores,comparisons=comparisons,measures={k:{q:statistics.median(x[q] for x in v) for q in ("far_mass","far_base","relative_delta")} for k,v in measures.items() if v},candidates=[k for k in "LG" if comparisons[k+"_vs_historical"]["pp"]>=2 and comparisons[k+"_vs_A"]["pp"]>=2 and safe(k)],global_memory_candidate=comparisons["G_vs_L"]["pp"]>=2 and comparisons["G_vs_G_disabled"]["pp"]>0 and safe("G"),note="33 real, 8 shuffled, 5 real still + 3 historical placeholders; A reused matched Exp55 uniform trained control, no new A training")
    (r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
