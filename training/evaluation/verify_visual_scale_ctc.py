"""Verify completed Exp37 paired same-budget visual data scaling."""
import argparse,collections,csv,hashlib,json,pathlib,statistics
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha,atomic_json
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    r=a.run;assert json.loads((r/"visual-status.json").read_text())["state"]=="complete"
    mh=sha(r/"manifest.json");assert mh=="97e890c531df823b6fd5e563cea83880b7eac8af996a1684f5bb5fc00a322c8d"
    m=json.loads((r/"manifest.json").read_text())
    assert sha(r.parent/"speaker-invariant-20261225/manifest.json")==m["source_manifest"]=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    start=sha(r.parent/"articulatory-20261225/A-visual-final.pt");assert start==m["start_sha"]=="8aa7b390ee0ac85d50ea03303b43ff69740b325210db8d9f28ac550c5aafe973"
    assert sha(a.data/"meta_train.csv")==m["meta_sha"]
    assert collections.Counter(x["speaker"] for x in m["fit_new"])==collections.Counter(x["speaker"] for x in m["fit_old"])
    assert all(x["paired_old_id"]==y["id"] and x["speaker"]==y["speaker"] for x,y in zip(m["fit_new"],m["fit_old"]))
    assert len({x["id"] for k in ("fit_old","fit_new","fit_still","dev","dev_still") for x in m[k]})==4460
    rows=[dict(x,condition=c) for key,c in (("dev","real"),("dev_still","still")) for x in m[key]]
    ids={x["id"] for x in rows};assert len(ids)==332
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    assert set(texts)==ids
    import torch
    torch.set_num_threads(2)
    common_sha=sha(r/"common-visual-final.pt");common=torch.load(r/"common-visual-final.pt",weights_only=True,map_location="cpu")
    assert common["n"]==2080 and common["config"]["manifest"]==mh and common["config"]["arm"]=="common" and common["config"]["start_sha"]==start and common["opt"]["state"]
    result={"common_sha":common_sha};preds={};cfgs={}
    for arm in ("A","B"):
        path=r/f"{arm}-visual-final.pt";ck=torch.load(path,weights_only=True,map_location="cpu");cfg=ck["config"];cfgs[arm]=cfg
        assert ck["n"]==4160 and cfg["steps"]==4160 and cfg["manifest"]==mh and cfg["start_sha"]==start and cfg["common_sha"]==common_sha and cfg["arm"]==arm
        for k in ("head","blocks"):assert set(ck[k])==set(common[k]) and any(not torch.equal(ck[k][x],common[k][x]) for x in ck[k]) and all(torch.isfinite(v).all() for v in ck[k].values())
        del ck
        folder=r/f"{arm}-ctc-dev";assert {x.stem for x in folder.glob("*.json")}==ids
        pp={};groups=collections.defaultdict(list)
        for row in rows:
            i=row["id"];v=json.loads((folder/(i+".json")).read_text());ref=texts[i] if row["condition"]=="real" else ""
            assert v["id"]==i and v["speaker"]==row["speaker"] and v["condition"]==row["condition"] and v["config"]==cfg and v["ref_chars"]==len(ref) and v["ref_sha"]==hashlib.sha256(ref.encode()).hexdigest()
            assert v["edits"]==edit_distance(ref,v["pred"]) and v["nonempty"]==bool(v["pred"])
            assert hashlib.sha256(texts[i].encode()).hexdigest()==row["text_sha"]
            pp[i]=v;groups[row["condition"]].append(v)
            if row["condition"]=="real":groups[row["speaker"]].append(v)
        def summarize(v):
            chars=sum(x["ref_chars"] for x in v);edits=sum(x["edits"] for x in v)
            return dict(clips=len(v),chars=chars,edits=edits,cer=100*edits/chars if chars else None,nonempty=sum(x["nonempty"] for x in v),exact=sum(x["edits"]==0 for x in v))
        metrics={k:summarize(v) for k,v in groups.items()};assert metrics["real"]["chars"]==13372
        preds[arm]=pp;result[arm]=dict(checkpoint_sha=sha(path),metrics=metrics,macro=statistics.mean(v["cer"] for k,v in metrics.items() if k not in ("real","still")))
    assert {k:v for k,v in cfgs["A"].items() if k!="arm"}=={k:v for k,v in cfgs["B"].items() if k!="arm"}
    real=[x["id"] for x in rows if x["condition"]=="real"];a1,b1=preds["A"],preds["B"]
    result["paired"]=dict(improved=sum(b1[i]["edits"]<a1[i]["edits"] for i in real),worse=sum(b1[i]["edits"]>a1[i]["edits"] for i in real),same=sum(b1[i]["edits"]==a1[i]["edits"] for i in real))
    atomic_json(r/"verified-summary.json",result);print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":main()
