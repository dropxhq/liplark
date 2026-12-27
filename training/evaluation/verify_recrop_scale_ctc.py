"""Independent Exp52 paired visual CTC acceptance from frozen manifest/results."""
import argparse,collections,hashlib,json,pathlib,os
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    r=a.run;mf=r/"manifest.json";m=json.loads(mf.read_text());assert sha(mf)=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f";assert json.loads((r/"status.json").read_text())["state"]=="complete"
    source=a.data/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json";assert sha(source)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    refs={x["index"]:x for x in json.loads(source.read_text())["rows"]};dev={x["index"]:x for x in m["dev"]};assert len(dev)==553 and sum(x["ref_chars"] for x in dev.values())==19730
    assert len(m["train"])==1314 and len({x["id"] for x in m["train"] if x["condition"]=="real"})==1282 and not {x["speaker"] for x in m["train"]}&{x["speaker"] for x in m["dev"]}
    import torch
    torch.set_num_threads(2)
    scores={};configs={};results={}
    for arm in "AB":
        d=r/f"{arm}-ctc-dev";files={int(p.stem):p for p in d.glob("*.json")};assert set(files)==set(dev)
        ckpath=r/f"{arm}-final.pt";ck=torch.load(ckpath,weights_only=True,map_location="cpu");cfg=ck["config"];assert ck["n"]==m["steps"]==1314 and cfg["manifest"]==sha(mf) and cfg["arm"]==arm
        assert all(torch.isfinite(t).all() for s in (ck["blocks"],ck["head"]) for t in s.values());del ck
        configs[arm]={k:v for k,v in cfg.items() if k!="arm"};people=collections.defaultdict(lambda:[0,0]);cnt=edits=static=exact=0;res={}
        for k,p in files.items():
            o=json.loads(p.read_text());row=dev[k];ref=refs[k]["ref"];h=hashlib.sha256(ref.encode()).hexdigest()
            assert o["config"]==cfg and o["condition"]==row["condition"] and o["speaker"]==row["speaker"] and o["ref_sha"]==row["ref_sha"]==h and o["ref_chars"]==row["ref_chars"]==len(ref)
            pred=o["pred"];e=edit_distance(ref,pred);assert e==o["edits"];res[k]=e
            if row["condition"]=="real":
                cnt+=1;edits+=e;exact+=int(e==0);people[row["speaker"]][0]+=e;people[row["speaker"]][1]+=len(ref)
            else:assert ref=="";static+=int(bool(pred))
        assert cnt==495 and len(people)==11
        scores[arm]=dict(edits=edits,chars=19730,cer=edits/19730*100,static_nonempty=static,static_n=58,exact=exact,checkpoint_sha=sha(ckpath),speakers=dict(people),macro_cer=float(np.mean([100*e/n for e,n in people.values()])))
        results[arm]=res;guard(a.run)
    assert configs["A"]==configs["B"];real=[k for k in dev if dev[k]["condition"]=="real"];diffs=[results["A"][k]-results["B"][k] for k in real]
    s=scores;sp=sorted(s["A"]["speakers"]);ds=np.array([s["A"]["speakers"][k][0]-s["B"]["speakers"][k][0] for k in sp]);ns=np.array([s["A"]["speakers"][k][1] for k in sp]);idx=np.random.default_rng(52026).integers(0,len(sp),(10000,len(sp)));ci=np.quantile(100*ds[idx].sum(1)/ns[idx].sum(1),[.025,.975]).tolist()
    gain=s["A"]["cer"]-s["B"]["cer"];o=dict(state="verified",manifest_sha=sha(mf),baseline_ctc_cer=m["ctc_baseline_edits"]/19730*100,arms=s,paired_gain_pp=gain,speaker_bootstrap_ci=ci,improved=sum(x>0 for x in diffs),worse=sum(x<0 for x in diffs),same=sum(x==0 for x in diffs),candidate=gain>=2 and s["B"]["static_nonempty"]<=s["A"]["static_nonempty"] and s["B"]["static_nonempty"]==0)
    (r/"verified-summary.json").write_text(json.dumps(o,indent=2));print(json.dumps(o,indent=2))
if __name__=="__main__":main()
