"""Independently verify 32 paired outputs against immutable dev manifest."""
import argparse,collections,csv,hashlib,json,pathlib,statistics
from training.evaluation.cer import normalize,edit_distance
from training.experiments.projector_copy_teacher import CACHE,MODEL
from training.experiments.speaker_invariant_ctc import sha,MANIFEST
def main():
    p=argparse.ArgumentParser()
    for n in ("data","run","source"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    p.add_argument("--mode",choices=["greedy","fusion"],required=True);a=p.parse_args()
    r=a.run;assert sha(r/"cache-manifest.json")==CACHE and sha(a.source/"manifest.json")==MANIFEST
    manifest=json.loads((r/"cache-manifest.json").read_text());rows=manifest["rows"][2080:];assert len(rows)==392
    assert collections.Counter(x["condition"] for x in rows)=={"real":300,"still":32,"shuffled":60}
    wanted={x["id"]:x for x in rows}
    assert sha(a.data/"meta_train.csv")==json.loads((a.source/"manifest.json").read_text())["metadata_sha"]["meta_train.csv"]
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for k,t in texts.items():assert hashlib.sha256(t.encode()).hexdigest()==wanted[k]["text_sha"]
    import torch
    torch.set_num_threads(2)
    def weights(d):
        h=hashlib.sha256()
        for k,t in d.items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    def stats(xs):
        n=sum(x["chars"] for x in xs);e=sum(x["edits"] for x in xs);s=sorted(x["seconds"] for x in xs)
        return dict(clips=len(xs),chars=n,edits=e,cer=100*e/n if n else None,exact=sum(x["pred"]==x["ref"] for x in xs),nonempty=sum(bool(x["pred"]) for x in xs),no_eos=sum(not x["finished"] for x in xs) if a.mode=="fusion" else sum(x["truncated"] for x in xs),median_s=statistics.median(s),p95_s=s[min(len(s)-1,int((len(s)-1)*.95))])
    summary=dict(mode=a.mode,arms={});allrows={};configs={}
    for arm in ("A","B"):
        cp=r/f"{arm}-bridge-final.pt";checkpoint_hash=sha(cp);d=torch.load(cp,map_location="cpu",weights_only=True);c=d["config"];configs[arm]=c
        assert d["n"]==2080 and c["cache"]==CACHE and c["teacher"]==MODEL and c["arm"]==arm
        assert weights(d["bridge"])!=c["bridge_initial"]
        assert d["original_projector_sha"]==c["projector_initial"] and (weights(d["visual_projector"])!=c["projector_initial"])==(arm=="B")
        folder=r/f"{arm}-{a.mode}";assert len(list(folder.glob("*.json")))==392
        xs=[]
        for i,row in enumerate(rows,2080):
            x=json.loads((folder/f"{i:04d}.json").read_text());assert x["row"]==row
            ref="" if row["condition"]=="still" else texts[row["id"]]
            assert x["ref"]==ref and x["chars"]==len(ref) and x["edits"]==edit_distance(ref,x["pred"]) and x["seconds"]>=0
            if a.mode=="greedy":assert x["config"]==c
            else:
                f=x["config"];assert f["checkpoint_sha"]==checkpoint_hash
                assert f["training_config"]==c and f["cache"]==CACHE and f["model"]==MODEL and f["visual_sha"]==manifest["visual_sha"] and (f["beta"],f["width"],f["k"],f["steps"],f["length_penalty"])==(.3,4,16,96,0)
                assert x["ctc_edits"]==edit_distance(ref,x["ctc_pred"])
            xs.append(x)
        allrows[arm]=xs
        real=[x for x in xs if x["row"]["condition"]=="real"];speakers={sp:stats([x for x in real if x["row"]["speaker"]==sp]) for sp in sorted({x["row"]["speaker"] for x in real})}
        assert len(speakers)==15
        summary["arms"][arm]=dict(checkpoint_sha=sha(cp),projector_sha=weights(d["visual_projector"]),bridge_sha=weights(d["bridge"]),groups={k:stats([x for x in xs if x["row"]["condition"]==k]) for k in ("real","still","shuffled")},speakers=speakers,macro_cer=statistics.mean(v["cer"] for v in speakers.values()))
        del d
    assert {k:v for k,v in configs["A"].items() if k not in ("arm","projector_lr")}=={k:v for k,v in configs["B"].items() if k not in ("arm","projector_lr")}
    sa=summary["arms"]["A"]["speakers"];sb=summary["arms"]["B"]["speakers"];worst=sorted(sa,key=lambda k:sa[k]["cer"],reverse=True)[:4]
    for arm in ("A","B"):
        v=summary["arms"][arm]["speakers"];summary["arms"][arm]["worst4_fixed_A"]=100*sum(v[k]["edits"] for k in worst)/sum(v[k]["chars"] for k in worst)
    pairs=list(zip(allrows["A"][:300],allrows["B"][:300]));assert all(x["row"]==y["row"] and x["row"]["condition"]=="real" for x,y in pairs)
    summary["paired"]=dict(improved=sum(y["edits"]<x["edits"] for x,y in pairs),worse=sum(y["edits"]>x["edits"] for x,y in pairs),same=sum(y["edits"]==x["edits"] for x,y in pairs),speaker_improved=sum(sb[k]["cer"]<sa[k]["cer"] for k in sa),speaker_worse=sum(sb[k]["cer"]>sa[k]["cer"] for k in sa),worst4_speakers=worst)
    if a.mode=="fusion":
        assert all(x["ctc_pred"]==y["ctc_pred"] for x,y in zip(allrows["A"],allrows["B"]))
    (r/f"{a.mode}-verified-summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps({k:{j:v for j,v in x.items() if j!="speakers"} for k,x in summary["arms"].items()},ensure_ascii=False));print(summary["paired"])
if __name__=="__main__":main()
