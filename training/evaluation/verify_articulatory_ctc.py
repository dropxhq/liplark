"""Verify completed experiment36, matched A/B and re-evaluate edits."""
import argparse, collections, csv, hashlib, json, pathlib, statistics
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha,atomic_json
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    r=a.run; source=r.parent/"speaker-invariant-20261225"
    assert json.loads((r/"visual-status.json").read_text())["state"]=="complete"
    mh=sha(source/"manifest.json");assert mh=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    lh=sha(r/"label-manifest.json");assert lh=="67d9ff38c3a76cf0510c306c2e0c367cfc79b9e0a0fceeb84ea2ef1e7cdd3a4e"
    start=sha(source/"A-visual-final.pt");assert start=="53cd0e8b67ac3e998693addd5716fca0b3b92d549a2619e9300c4de01d3d44fd"
    m=json.loads((source/"manifest.json").read_text());l=json.loads((r/"label-manifest.json").read_text());lab={x["id"]:x for x in l["rows"]}
    assert sha(a.data/"meta_train.csv")==m["metadata_sha"]["meta_train.csv"];rows=[dict(x,condition=c) for key,c in (("dev_real","real"),("dev_still_source","still")) for x in m["sets"][key]]
    ids={x["id"] for x in rows};assert len(ids)==332
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    assert set(texts)==ids
    import torch
    torch.set_num_threads(2)
    old=torch.load(source/"A-visual-final.pt",weights_only=True,map_location="cpu")
    result={};preds={};cfgs={}
    for arm in ("A","B"):
        path=r/f"{arm}-visual-final.pt";ck=torch.load(path,weights_only=True,map_location="cpu");cfg=ck["config"];cfgs[arm]=cfg
        assert ck["n"]==2080 and cfg["manifest"]==mh and cfg["label_sha"]==lh and cfg["start_sha"]==start and cfg["arm"]==arm
        assert cfg["aux_weight"]==(.1 if arm=="B" else 0.)
        assert (ck["aux"] is None)==(arm=="A")
        for k in ("head","blocks"):assert set(ck[k])==set(old[k]) and any(not torch.equal(ck[k][x],old[k][x]) for x in ck[k])
        if arm=="B":assert all(torch.isfinite(v).all() for v in ck["aux"].values())
        del ck
        folder=r/f"{arm}-ctc-dev";assert {x.stem for x in folder.glob("*.json")}==ids
        pp={};groups=collections.defaultdict(list);aux=collections.defaultdict(lambda:[0,0,0])
        for row in rows:
            i=row["id"];v=json.loads((folder/(i+".json")).read_text());ref=texts[i] if row["condition"]=="real" else ""
            assert v["id"]==i and v["speaker"]==row["speaker"] and v["condition"]==row["condition"] and v["config"]==cfg and v["ref_chars"]==len(ref) and v["ref_sha"]==hashlib.sha256(ref.encode()).hexdigest()
            assert v["edits"]==edit_distance(ref,v["pred"]) and v["nonempty"]==bool(v["pred"])
            assert hashlib.sha256(texts[i].encode()).hexdigest()==row["text_sha"]
            pp[i]=v;groups[row["condition"]].append(v)
            if row["condition"]=="real":groups[row["speaker"]].append(v)
            if arm=="B":
                for k,vocab in l["summary"]["vocab"].items():
                    h=v["aux_pred"][k];assert all(isinstance(j,int) and 0<j<len(vocab) for j in h)
                    t=lab[i][k] if row["condition"]=="real" else [];d=edit_distance(t,[vocab[j] for j in h])
                    if row["condition"]=="real":aux[k][0]+=len(t);aux[k][1]+=d
                    else:aux[k][2]+=bool(h)
        def summarize(v):
            chars=sum(x["ref_chars"] for x in v);edits=sum(x["edits"] for x in v)
            return dict(clips=len(v),chars=chars,edits=edits,cer=100*edits/chars if chars else None,nonempty=sum(x["nonempty"] for x in v),exact=sum(x["edits"]==0 for x in v))
        metrics={k:summarize(v) for k,v in groups.items()};assert metrics["real"]["chars"]==13372
        preds[arm]=pp;result[arm]=dict(checkpoint_sha=sha(path),metrics=metrics,macro=statistics.mean(v["cer"] for k,v in metrics.items() if k not in ("real","still")),aux={k:dict(tokens=n,edits=e,error_rate=100*e/n,static_nonempty=s) for k,(n,e,s) in aux.items()})
    assert {k:v for k,v in cfgs["A"].items() if k not in ("arm","aux_weight")}=={k:v for k,v in cfgs["B"].items() if k not in ("arm","aux_weight")}
    real=[x["id"] for x in rows if x["condition"]=="real"];a1,b1=preds["A"],preds["B"]
    result["paired"]=dict(improved=sum(b1[i]["edits"]<a1[i]["edits"] for i in real),worse=sum(b1[i]["edits"]>a1[i]["edits"] for i in real),same=sum(b1[i]["edits"]==a1[i]["edits"] for i in real))
    atomic_json(r/"verified-summary.json",result);print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":main()
