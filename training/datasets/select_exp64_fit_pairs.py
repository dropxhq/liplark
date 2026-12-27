"""Freeze a fit-only speaker/duration-balanced selection before any recrop scoring."""
import argparse,collections,csv,hashlib,json,pathlib,random
from training.datasets.select_raw_face_train_ranges import sha,atomic,SPLIT,META
from training.evaluation.cer import normalize

def load(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    a=p.parse_args()
    d,r=a.data,a.run;r.mkdir(exist_ok=True,parents=True)
    raw=d/"raw-train-20261227";idx=raw/"fit-face-local-index.json";summary=load(raw/"index-verified-summary.json")
    assert summary["state"]=="verified_public_volume_prefix_index" and summary["index_sha"]==sha(idx)
    index={x["id"]:x for x in load(idx)["samples"]}
    deep=d/"qwen-asr-vision/visual-deep-scale-20261226/fit-manifest.json"
    sp=d/"qwen-asr-vision/speaker-invariant-20261225/manifest.json";assert sha(sp)==SPLIT
    fit=set(load(sp)["split_speakers"]["fit"])
    rows=[x for x in load(deep)["rows"] if x["id"] in index]
    assert len(rows)==summary["common_exp60"]==20054 and len({x["speaker"] for x in rows})==142
    met=d/"meta_train.csv";assert sha(met)==META
    with met.open(encoding="utf-8-sig") as f:
        labels={x["ID"]:x["TEXT"] for x in csv.DictReader(f)}
    def digest(t):return hashlib.sha256(t.encode()).hexdigest()
    assert all(x["speaker"] in fit and x["speaker"]==index[x["id"]]["speaker"]
               and index[x["id"]]["text_sha"]==digest(labels[x["id"]])
               and x["text_sha"]==digest(normalize(labels[x["id"]]))
               and x["chars"]==len(normalize(labels[x["id"]])) for x in rows)
    durations=sorted(x["frames"] for x in rows)
    cuts=[durations[len(rows)*j//4] for j in (1,2,3)]
    bins=collections.defaultdict(lambda:collections.defaultdict(list))
    for x in rows:
        b=sum(x["frames"]>c for c in cuts)
        bins[x["speaker"]][b].append(x)
    seed=640127
    for s,groups in bins.items():
        for b,values in groups.items():
            values.sort(key=lambda x:hashlib.sha256(f"{seed}:{x['id']}".encode()).hexdigest())
    people=sorted(bins)
    out=[]
    for roundno in range(len(rows)): # deterministic, bounded by pool size
        ordered=people[:]
        random.Random(seed+roundno).shuffle(ordered)
        changed=False
        for s in ordered:
            start=(roundno+int(s))%4
            for shift in range(4):
                b=(start+shift)%4
                if bins[s][b]:
                    x=bins[s][b].pop(0)
                    out.append(dict(id=x["id"],speaker=s,text_sha=x["text_sha"],raw_text_sha=index[x["id"]]["text_sha"],official_sha=x["video_sha"],official_frames=x["frames"],duration_bin=b))
                    changed=True
                    break
            if len(out)==7680:break
        if len(out)==7680 or not changed:break
    assert len(out)==7680 and len({x["id"] for x in out})==7680 and len({x["speaker"] for x in out[:512]})==142
    result=dict(state="selected_before_recrop",seed=seed,index_sha=sha(idx),deep_manifest_sha=sha(deep),split_sha=sha(sp),metadata_sha=sha(met),common_fit_count=len(rows),duration_cut_frames=cuts,primary=6144,reserve=1536,pilot=512,quality_policy=dict(min_valid_fraction=.95,max_missing_run=5),rows=out)
    target=r/"selection.json"
    if target.exists():assert load(target)==result
    else:atomic(target,result)
    print(json.dumps(dict(pilot=512,primary=6144,reserve=1536,speakers=len({x["speaker"] for x in out[:512]}),cuts=cuts,pilot_bins=dict(collections.Counter(x["duration_bin"] for x in out[:512])),selection_sha=sha(target))))

if __name__=="__main__":main()
