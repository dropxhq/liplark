"""Offline paired diagnostics of completed ablation 29 (no model imports).

Deterministic minimum edit alignment, preferring diagonal then deletion then
insertion. Reference-dependent bins are diagnostic only, never inference data.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from .cer import normalize,edit_distance
from .ctc_prefix_experiment import sha
from .prefix_kv_audit import checked_reference

def match(ref,hyp):
    dp=[[0]*(len(hyp)+1) for _ in range(len(ref)+1)]
    for i in range(len(ref)+1): dp[i][0]=i
    for j in range(len(hyp)+1): dp[0][j]=j
    for i,a in enumerate(ref,1):
        for j,b in enumerate(hyp,1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(a!=b))
    i,j=len(ref),len(hyp)
    good=set()
    ops=Counter()
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(ref[i-1]!=hyp[j-1]):
            if ref[i-1]==hyp[j-1]: good.add(i-1)
            else: ops["sub"]+=1
            i-=1;j-=1
        elif i and dp[i][j]==dp[i-1][j]+1:
            ops["del"]+=1;i-=1
        else:
            ops["ins"]+=1;j-=1
    assert sum(ops.values())==dp[-1][-1]==edit_distance(ref,hyp)
    return good,ops

HEADS=("ctc","beam0","fusion")
def summary(rows):
    n=sum(r["n"] for r in rows)
    combos=Counter()
    edits={h:Counter() for h in HEADS}
    for r in rows:
        combos.update(r["combos"])
        for h in HEADS: edits[h].update(r["ops"][h])
    assert sum(combos.values())==n
    return dict(clips=len(rows),chars=n,combo=dict(combos),
                all_wrong_percent=100*combos["000"]/n,
                ctc_and_fusion_wrong_percent=100*(combos["000"]+combos["010"])/n,
                cer={h:100*sum(edits[h].values())/n for h in HEADS},
                edits={h:dict(edits[h]) for h in HEADS})

def bins(rows,key):
    ordered=sorted(rows,key=lambda r:(r[key],r["id"]))
    result=[[],[],[]]
    for i,r in enumerate(ordered): result[min(2,i*3//len(ordered))].append(r)
    return result

def analyze(reference,quality):
    manifest=json.loads((reference/"manifest.json").read_text())
    mh=sha(reference/"manifest.json")
    qrows=[json.loads(line) for line in quality.read_text().splitlines() if line.strip()]
    q={r["id"]:r for r in qrows}
    real=[r for r in manifest["rows"] if r["condition"]=="real"]
    assert len(q)==len(qrows)==len(real)==495 and set(q)=={r["id"] for r in real}
    rows=[]
    for r in real:
        p=checked_reference(mh,r,json.loads((reference/"full"/f'{r["index"]:04d}.json').read_text()))
        ref=normalize(r["ref"])
        heads=dict(ctc=normalize(r["ctc_pred"]),beam0=p["arms"][0]["pred"],fusion=p["arms"][2]["pred"])
        good,ops={},{}
        for h in HEADS: good[h],ops[h]=match(ref,heads[h])
        combo=Counter("".join(str(int(i in good[h])) for h in HEADS) for i in range(len(ref)))
        f=q[r["id"]]
        duration=f["nframes"]/25
        rows.append(dict(id=r["id"],speaker=r["id"].split("_")[0],n=len(ref),
                         combos=combo,ops=ops,duration=duration,rate=len(ref)/duration,
                         length=len(ref),brightness=f["brightness"],sharpness=f["sharpness"],motion=f["motion"]))
    by_speaker=defaultdict(list)
    for r in rows: by_speaker[r["speaker"]].append(r)
    assert len(by_speaker)==11 and all(len(v)==45 for v in by_speaker.values())
    fields=("motion","duration","length","rate","brightness","sharpness")
    strat={}
    for k in fields:
        within=[[],[],[]]
        for group in by_speaker.values():
            for idx,b in enumerate(bins(group,k)): within[idx].extend(b)
        strat[k]=dict(global_bins=[summary(b) for b in bins(rows,k)],within_speaker=[summary(b) for b in within])
    return dict(manifest_sha=mh,quality_sha=sha(quality),head_order=HEADS,
                total=summary(rows),speakers={k:summary(v) for k,v in sorted(by_speaker.items())},strata=strat)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--quality",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.reference.resolve() in a.out.resolve().parents:
        raise ValueError("write outside immutable reference")
    result=analyze(a.reference,a.quality)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False))
    tmp.replace(a.out)
    print(json.dumps(result["total"],ensure_ascii=False,indent=2))

if __name__=="__main__": main()
