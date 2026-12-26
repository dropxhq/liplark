"""Independent CPU metric and checkpoint audit of the small Exp40 component split."""
import argparse,csv,hashlib,json,pathlib,collections,statistics
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha

def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 import torch
 torch.set_num_threads(2);torch.set_num_interop_threads(1);r=a.run
 assert json.loads((r/"status.json").read_text())["state"]=="complete"
 m=json.loads((r/"manifest.json").read_text());idx=json.loads((r/"feature-index.json").read_text());assert idx["manifest_sha"]==sha(r/"manifest.json")
 val={x["index"]:x["row"] for x in idx["records"] if x["row"]["split"]=="dev"};assert len(val)==31 and sum(x["condition"]=="real" for x in val.values())==27
 assert sha(a.data/"meta_train.csv")==m["meta_sha"]
 with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:txt={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in {y["id"] for y in val.values()}}
 outs={};configs={};hashes={}
 for arm in ("base","A","B"):
    if arm!="base":
        assert "SMOKE PASS "+arm in (r/f"{arm}-smoke.log").read_text() and "TRAIN COMPLETE "+arm in (r/f"{arm}-train.log").read_text()
        path=r/f"{arm}-final.pt";d=torch.load(path,map_location="cpu",weights_only=True);assert d["n"]==204 and d["config"]["arm"]==arm;configs[arm]=d["config"];hashes[arm]=sha(path)
    folder=r/f"{arm}-eval";records={}
    for p in folder.glob("*.json"):
        x=json.loads(p.read_text());i=x["index"];row=val[i];assert i not in records and (x["id"],x["speaker"],x["condition"],x["ref_sha"])==(row["id"],row["speaker"],row["condition"],row["ref_sha"])
        text="" if row["condition"]=="still" else txt[row["id"]]
        assert len(text)==x["n"] and x["ref_sha"]==hashlib.sha256(text.encode()).hexdigest() and edit_distance(text,x["pred"])==x["edits"] and edit_distance(text,x["ctc_pred"])==x["ctc_edits"]
        configs.setdefault(arm,x["config"]);assert x["config"]==configs[arm]
        records[i]=x
    assert set(records)==set(val);outs[arm]=records
 assert all({k:v for k,v in configs[x].items() if k!="arm"}=={k:v for k,v in configs["base"].items() if k!="arm"} for x in ("A","B"))
 assert configs["A"]["manifest_sha"]==sha(r/"manifest.json") and configs["A"]["feature_index_sha"]==sha(r/"feature-index.json") and configs["A"]["steps"]==204
 def metric(z):
    n=sum(x["n"] for x in z);e=sum(x["edits"] for x in z);c=sum(x["ctc_edits"] for x in z)
    return dict(clips=len(z),chars=n,edits=e,cer=100*e/n if n else None,ctc_edits=c,ctc_cer=100*c/n if n else None,nonempty=sum(bool(x["pred"]) for x in z),noeos=sum(not x["finished"] for x in z),exact=sum(x["edits"]==0 for x in z),median_seconds=statistics.median(x["seconds"] for x in z))
 metrics={arm:{cond:metric([x for x in rows.values() if x["condition"]==cond]) for cond in ("real","still")} for arm,rows in outs.items()}
 per={arm:{sp:metric([x for x in rows.values() if x["condition"]=="real" and x["speaker"]==sp]) for sp in m["split"]["component_dev"]} for arm,rows in outs.items()}
 pairs=[(outs["A"][i]["edits"],outs["B"][i]["edits"]) for i,row in val.items() if row["condition"]=="real"]
 result=dict(state="verified",manifest_sha=sha(r/"manifest.json"),feature_index_sha=sha(r/"feature-index.json"),checkpoints=hashes,configs=configs,metrics=metrics,component_dev_per_speaker=per,B_better=sum(b<a for a,b in pairs),B_worse=sum(b>a for a,b in pairs),same=sum(a==b for a,b in pairs))
 (r/"verified-summary.json").write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ("configs","component_dev_per_speaker")},indent=2))
if __name__=="__main__":main()
