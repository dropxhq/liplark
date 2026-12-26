"""Verify Exp49 character vs audio-unit auxiliary visual CTC paired diagnostic."""
import argparse,collections,csv,hashlib,json,pathlib,statistics
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha,atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();r=a.run
    assert json.loads((r/"visual-status.json").read_text())["state"]=="complete"
    mh=sha(r/"manifest.json");assert mh=="8b89ec5bdf9e5282e6342db46b5fe963c7fd5c22a1711da1ede0cb9b5872385d"
    m=json.loads((r/"manifest.json").read_text());src=r.parent/"visual-scale-4096-20261225";assert sha(src/"manifest.json")==m["source_sha"] and sha(src/"B-visual-final.pt")==m["start_sha"]
    prior=json.loads((src/"manifest.json").read_text())
    assert sha(r/"unit-labels.json")==m["unit_manifest_sha"] and sha(r/"codebook.pt")==m["codebook_sha"]
    assert m["fit"]==json.loads((r/"unit-labels.json").read_text())["rows"]
    split=json.loads((r.parent/"speaker-invariant-20261225/manifest.json").read_text())["split_speakers"]
    assert all(x["speaker"] in split["fit"] for x in m["fit"]+m["still"])
    for k,j in (("dev","dev"),("devstill","dev_still")):
        assert all(x in prior[j] for x in m[k])
    assert not {x["speaker"] for x in m["fit"]+m["still"]}&{x["speaker"] for x in m["dev"]+m["devstill"]}
    assert sha(a.data/"meta_train.csv")==m["meta_sha"]
    rows=[dict(x,condition=c) for k,c in (("dev","real"),("devstill","still")) for x in m[k]]
    ids={x["id"] for x in rows};assert len(ids)==332
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    assert set(texts)==ids
    import torch
    torch.set_num_threads(2);base=torch.load(src/"B-visual-final.pt",weights_only=True,map_location="cpu");assert base["n"]==4160
    base_last={"0."+k.split(".",1)[1]:v for k,v in base["blocks"].items() if k.startswith("1.")}
    result={};preds={};cfgs={}
    for arm in ("A","B"):
        path=r/f"{arm}-visual-final.pt";ck=torch.load(path,weights_only=True,map_location="cpu");cfg=ck["config"];cfgs[arm]=cfg
        assert ck["n"]==cfg["steps"]==528 and cfg["manifest"]==mh and cfg["start_sha"]==m["start_sha"] and cfg["arm"]==arm
        assert cfg["unit_ctc_lambda"]==(.1 if arm=="B" else 0.)
        if arm=="A":assert ck["adv"] is None
        else:assert ck["adv"]["weight"].shape==(65,768) and all(torch.isfinite(v).all() for v in ck["adv"].values())
        for k,b in (("head",base["head"]),("blocks",base_last)):
            assert set(ck[k])==set(b) and any(not torch.equal(ck[k][x],b[x]) for x in b) and all(torch.isfinite(v).all() for v in ck[k].values())
        folder=r/f"{arm}-ctc-dev";assert {x.stem for x in folder.glob("*.json")}==ids;pp={};groups=collections.defaultdict(list)
        for row in rows:
            i=row["id"];v=json.loads((folder/(i+".json")).read_text());ref=texts[i] if row["condition"]=="real" else ""
            assert v["id"]==i and v["speaker"]==row["speaker"] and v["condition"]==row["condition"] and v["config"]==cfg and v["ref_chars"]==len(ref)
            assert v["edits"]==edit_distance(ref,v["pred"]) and v["nonempty"]==bool(v["pred"]) and hashlib.sha256(texts[i].encode()).hexdigest()==row["text_sha"]
            pp[i]=v;groups[row["condition"]].append(v)
            if row["condition"]=="real":groups[row["speaker"]].append(v)
        def summarize(v):
            chars=sum(x["ref_chars"] for x in v);edits=sum(x["edits"] for x in v)
            return dict(clips=len(v),chars=chars,edits=edits,cer=100*edits/chars if chars else None,nonempty=sum(x["nonempty"] for x in v),exact=sum(x["edits"]==0 for x in v))
        metrics={k:summarize(v) for k,v in groups.items()};assert metrics["real"]["chars"]==13372
        preds[arm]=pp;result[arm]=dict(checkpoint_sha=sha(path),metrics=metrics,macro=statistics.mean(v["cer"] for k,v in metrics.items() if k not in ("real","still")))
    assert {k:v for k,v in cfgs["A"].items() if k not in ("arm","unit_ctc_lambda")}=={k:v for k,v in cfgs["B"].items() if k not in ("arm","unit_ctc_lambda")}
    real=[x["id"] for x in rows if x["condition"]=="real"];a1,b1=preds["A"],preds["B"]
    result["paired"]=dict(improved=sum(b1[i]["edits"]<a1[i]["edits"] for i in real),worse=sum(b1[i]["edits"]>a1[i]["edits"] for i in real),same=sum(b1[i]["edits"]==a1[i]["edits"] for i in real))
    result["gain_pp"]=result["A"]["metrics"]["real"]["cer"]-result["B"]["metrics"]["real"]["cer"]
    result["qualified"]=result["gain_pp"]>=2 and result["B"]["metrics"]["still"]["nonempty"]==0
    atomic_json(r/"verified-summary.json",result);print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":main()
