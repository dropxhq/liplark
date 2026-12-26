"""Fixed speaker-balanced fit-only subset of historical verified caches."""
import argparse,collections,json,pathlib,random
from training.evaluation.ctc_prefix_experiment import sha
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    root=a.data/"qwen-asr-vision";src=root/"historical-projector-20261225/train-manifest.json";split=root/"speaker-invariant-20261225/manifest.json"
    assert sha(split)=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    sets=json.loads(split.read_text())["split_speakers"];fit=set(sets["fit"]);assert len(fit)==145 and not fit&set(sets["locked"]+sets["dev"])
    base=json.loads(src.read_text());assert len(base["rows"])==2080
    real=collections.defaultdict(list);still=[]
    for x in base["rows"]:
        r=x["row"];sp=r["id"].split("_")[0]
        if sp not in fit:continue
        assert r["split"]=="train"
        if r["condition"]=="real":real[sp].append(x)
        elif r["condition"]=="still":still.append(x)
    rng=random.Random(432025)
    speakers=sorted(real);rng.shuffle(speakers)
    for sp in speakers:rng.shuffle(real[sp])
    picked=[]
    while len(picked)<512:
        for sp in speakers:
            if real[sp] and len(picked)<512:picked.append(real[sp].pop())
    rng.shuffle(still);assert len(still)>=16;still=still[:16]
    rows=picked+still
    assert len({x["row"]["id"] for x in rows})==528
    for x in rows:
        assert sha(root/x["feature"])==x["feature_sha"]
        if x["teacher"]:assert sha(root/x["teacher"])==x["teacher_sha"]
    obj=dict(source_manifest=sha(src),split_manifest=sha(split),rows=rows,epochs=2,steps=1088,real=512,still=16,static_repeats=2,seed=432026,lr=.0002,kd=.3,temperature=2.,density_regularization=.02,speaker_count=len({x["row"]["id"].split("_")[0] for x in picked}))
    a.run.mkdir(parents=True,exist_ok=True);dst=a.run/"train-manifest.json";s=json.dumps(obj,sort_keys=True,ensure_ascii=False)
    if dst.exists():assert dst.read_text()==s
    else:dst.write_text(s)
    print("PREPARED",sha(dst),obj["speaker_count"],len(rows))
if __name__=="__main__":main()
