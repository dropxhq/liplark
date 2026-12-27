"""Exp55 independent pilot verifier, A/B differing only in KD reliability weights."""
import argparse,collections,hashlib,json,os,pathlib,statistics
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
    src=r.parent/"crop-parity-fixed647-20261225";fm=src/"recrop-feature-manifest.json";assert sha(fm)=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
    fr={q["index"]:q for q in json.loads(fm.read_text())["rows"]}
    mf=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(mf)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pilot=choose(m["rows"]);rows={x["index"]:x for x in m["rows"] if x["index"] in pilot}
    audit=r/"audit.json";aud=json.loads(audit.read_text());assert aud["state"]=="verified" and aud["candidate"] and aud["source_sha"]=="3d4a2890c229b296b059bbd5bbcb1e2027d4ce0319bad6d3cdd75944ae02b4c6"
    import torch
    torch.set_num_threads(2)
    vals={};configs={}
    for arm in "AB":
        ck=r/f"{arm}-final.pt";csha=sha(ck);d=torch.load(ck,map_location="cpu",weights_only=True);cfg=d["config"]
        assert cfg["arm"]==arm and cfg["audit_sha"]==sha(audit) and cfg["train_manifest_sha"]==aud["source_sha"] and cfg["pilot"]==pilot and d["n"]==cfg["train_steps"]==1088 and cfg["bridge_sha"]==m["provenance"]["bridge_sha"]
        assert cfg["confidence"]==("uniform" if arm=="A" else "0.25+p_ref_lower_bound_norm_per_clip");assert sum(t.numel() for t in d["bridge"].values())==3285888
        h=hashlib.sha256()
        for k,v in d["bridge"].items():assert torch.isfinite(v).all();h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
        assert h.hexdigest()==d["bridge_weight_sha"];del d
        configs[arm]={k:v for k,v in cfg.items() if k not in ("arm","confidence")};files={int(f.stem):f for f in (r/f"{arm}-dev").glob("*.json")};assert set(files)==set(rows)
        for i,f in files.items():
            o=json.loads(f.read_text());row=rows[i];bp=src/"qwen-recrop-results"/f"{i:04d}.json";base=json.loads(bp.read_text())
            assert o["config"]==cfg and o["checkpoint_sha"]==csha and o["id"]==row["id"] and o["condition"]==row["condition"] and o["ref_n"]==len(row["ref"]) and o["baseline_sha"]==sha(bp) and o["feature_sha"]==fr[i]["feature_sha"]
            assert not differences(o["control"],base["output"]) and base["ref_sha"]==hashlib.sha256(row["ref"].encode()).hexdigest()
            for name in ("control","output"):assert o[name]["edits"]==edit_distance(row["ref"],o[name]["pred"])
            vals.setdefault("historical",{})[i]=base["output"];vals.setdefault(arm,{})[i]=o["output"]
    assert configs["A"]==configs["B"]
    scores={}
    for label,v in vals.items():
        agg=collections.defaultdict(lambda:[0,0]);groups={}
        for k in ("real","shuffled","still"):
            ids=[i for i,x in rows.items() if x["condition"]==k];char=sum(len(rows[i]["ref"]) for i in ids);ed=sum(v[i]["edits"] for i in ids)
            groups[k]=dict(n=len(ids),edits=ed,chars=char,cer=100*ed/char if char else None,unfinished=sum(not v[i]["finished"] for i in ids),nonempty=sum(bool(v[i]["pred"]) for i in ids),median_s=statistics.median(v[i]["seconds"] for i in ids))
            if k=="real":
                for i in ids:
                    s=rows[i]["id"].split("_")[0];agg[s][0]+=v[i]["edits"];agg[s][1]+=len(rows[i]["ref"])
        assert len(agg)==11 and groups["real"]["chars"]==1262
        scores[label]=dict(groups=groups,speakers=dict(agg))
    assert scores["historical"]["groups"]["real"]["edits"]==654
    def gain(a,b):
        x,y=scores[a],scores[b];sp=sorted(x["speakers"]);d=np.array([x["speakers"][s][0]-y["speakers"][s][0] for s in sp]);n=np.array([x["speakers"][s][1] for s in sp]);idx=np.random.default_rng(550127).integers(0,len(sp),(10000,len(sp)));ds=[vals[a][i]["edits"]-vals[b][i]["edits"] for i,q in rows.items() if q["condition"]=="real"]
        return dict(pp=float(100*d.sum()/n.sum()),ci=np.quantile(100*d[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist(),improved=sum(z>0 for z in ds),worse=sum(z<0 for z in ds),same=sum(z==0 for z in ds))
    comparisons={"B_vs_A":gain("A","B"),"B_vs_hist":gain("historical","B"),"A_vs_hist":gain("historical","A")}
    def safe(k):
        return scores[k]["groups"]["real"]["unfinished"]<=scores["historical"]["groups"]["real"]["unfinished"] and scores[k]["groups"]["still"]["nonempty"]==0
    out=dict(state="verified",audit_sha=sha(audit),scores=scores,comparisons=comparisons,candidates=[k for k in "AB" if comparisons[k+"_vs_hist"]["pp"]>=2 and safe(k)],confidence_candidate=comparisons["B_vs_A"]["pp"]>=2 and comparisons["B_vs_hist"]["pp"]>=2 and safe("B"),note="33 real data points, 8 shuffled, 5 actual tracked still + 3 historical placeholders; pilot only")
    (r/"verified-summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
