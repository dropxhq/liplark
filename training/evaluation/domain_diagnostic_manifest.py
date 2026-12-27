"""Freeze matched train-bridge-seen / same-speaker unseen / dev sample triplets before scoring."""
import argparse,collections,hashlib,json,os,pathlib,random,math
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.experiments.recrop_scale_ctc import write
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    root=a.data/"qwen-asr-vision";raw=a.run.parent;pool=raw/"scale-recrop-ctc-20261226/manifest.json";eligible=raw/"scale-fit-recrops-20261226/eligible-fit-manifest.json";hist=root/"historical-projector-20261225/train-manifest.json"
    assert sha(pool)=="1a15854718ac57cb6d8776db79509f9bb8ffcea4a6ec392ae50bb0c94aed0a3f" and sha(eligible)=="fa0ade37156d23b22aa9a035c07f49454e42459bf8016780ff32d632f103fffa"
    m=json.loads(pool.read_text());e={x["id"]:x for x in json.loads(eligible.read_text())["rows"]}
    h=json.loads(hist.read_text());seen={x["row"]["id"] for x in h["rows"] if x["row"]["condition"]=="real"};assert len(seen)==2048 and h["source_bridge"]=="1b51cd3b84951feb019102c6605af246831240e7e0fb63100e8df1936715c755"
    ref=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(ref)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    fm=raw/"crop-parity-fixed647-20261225/recrop-feature-manifest.json";assert sha(fm)=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3";fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
    train=[dict(x,frames=e[x["id"]]["raw_frames"]) for x in m["train"] if x["condition"]=="real"];dev=[x for x in m["dev"] if x["condition"]=="real"];assert len(train)==1282 and len(dev)==495
    assert not {x["speaker"] for x in train}&{x["speaker"] for x in dev}
    seen_rows=[x for x in train if x["id"] in seen];unseen=[x for x in train if x["id"] not in seen];assert len(seen_rows)==92 and len({x["speaker"] for x in seen_rows})==67
    rng=random.Random(570126);rng.shuffle(seen_rows);used=set();usedsp=set();dc=collections.Counter();triples=[]
    def cost(x,y):return abs(math.log(y["frames"]/x["frames"]))+abs(math.log(y["ref_chars"]/x["ref_chars"]))
    def okay(x,y):return all(.75<=y[k]/x[k]<=1.25 for k in ("frames","ref_chars"))
    for x in seen_rows:
        if x["speaker"] in usedsp:continue
        bs=[b for b in unseen if b["speaker"]==x["speaker"] and b["id"] not in used and okay(x,b)]
        if not bs:continue
        b=min(bs,key=lambda q:(cost(x,q),q["id"]))
        cs=[c for c in dev if c["id"] not in used and dc[c["speaker"]]<5 and okay(x,c) and okay(b,c)]
        if not cs:continue
        c=min(cs,key=lambda q:(dc[q["speaker"]],cost(x,q)+cost(b,q),q["id"]))
        triples.append(dict(pair=len(triples),A=x,B=b,C=dict(c,feature_sha=fr[c["index"]]["feature_sha"])))
        usedsp.add(x["speaker"]);used.update([x["id"],b["id"],c["id"]]);dc[c["speaker"]]+=1
        if len(triples)>=55:break
    assert len(triples)>=33 and len(dc)==11
    conf=dict(source_sha=sha(pool),eligible_sha=sha(eligible),bridge_training_sha=sha(hist),reference_sha=sha(ref),feature_sha=sha(fm),seed=570126,rule="per-fit-speaker one pair; B and C within 25% frames & ref chars; C cap5; greedy prior to any score",triples=triples)
    fn=a.run/"manifest.json"
    if fn.exists():assert json.loads(fn.read_text())==conf
    else:write(fn,conf)
    print("manifest",sha(fn),"triplets",len(triples),"dev speakers",dict(dc),flush=True)
if __name__=="__main__":main()
