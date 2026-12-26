"""Build a deterministic, speaker-disjoint research manifest from metadata.

No decoded audio/video or model weights. Store only local sample IDs and
normalized transcript hashes; caller retrieves original labels when training.
"""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile
from training.evaluation.cer import normalize

SEED="liplark-exp31-speaker-split-v1"

def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def rank(values,purpose):
    return sorted(values,key=lambda x:(digest(SEED+"|"+purpose+"|"+x),x))

def read_meta(path):
    out={}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            i=r["ID"]
            if i in out or not normalize(r["TEXT"]):
                raise ValueError("duplicate ID or empty transcript")
            out[i]=dict(id=i,speaker=i.split("_")[0],
                        text_sha=digest(normalize(r["TEXT"])),
                        chars=len(normalize(r["TEXT"])))
    return out

def make(data):
    train=read_meta(data/"meta_train.csv")
    official_val=read_meta(data/"meta_valid.csv")
    people=defaultdict(list)
    for i,r in train.items():
        people[r["speaker"]].append(i)
    assert len(train)==30341 and len(people)==175
    other_speakers={r["speaker"] for r in official_val.values()}
    assert len(official_val)==1959 and len(other_speakers)==11 and not set(people)&other_speakers
    ordered=rank(people,"split")
    groups={"fit":ordered[30:],"dev":ordered[:15],"locked":ordered[15:30]}
    split_speakers={g:set(v) for g,v in groups.items()}
    assert all(not a&b for i,a in enumerate(split_speakers.values()) for b in list(split_speakers.values())[i+1:])
    def choose(group,total,exclude=()):
        exclude=set(exclude)
        selected=[]
        speakers=rank(groups[group],group+"-quota-"+str(total))
        quotient,remainder=divmod(total,len(speakers))
        for k,s in enumerate(speakers):
            n=quotient+(k<remainder)
            candidates=rank([x for x in people[s] if x not in exclude],group+"-clips")
            assert len(candidates)>=n
            selected.extend(candidates[:n])
        assert len(selected)==total
        return rank(selected,group+"-order-"+str(total))
    fit=choose("fit",2048)
    dev=choose("dev",300)
    locked=choose("locked",300)
    still_fit=choose("fit",32,fit)
    still_dev=choose("dev",32,dev)
    still_locked=choose("locked",32,locked)
    sets=dict(fit_real=fit,fit_still_source=still_fit,dev_real=dev,dev_still_source=still_dev,
              locked_real=locked,locked_still_source=still_locked)
    assert sum(map(len,sets.values()))==len(set().union(*map(set,sets.values())))
    fit_by_speaker=defaultdict(list)
    for i in fit:
        fit_by_speaker[train[i]["speaker"]].append(i)
    # Preflight is a subset of training only, never dev or lock, 64 people.
    preflight=[rank(fit_by_speaker[s],"alignment-preflight")[0]
               for s in rank(fit_by_speaker,"alignment-people")[:64]]
    assert len(preflight)==64 and set(preflight)<=set(fit)
    def file_sha(p):
        with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
    # Check central-directory membership only, not decoded contents.
    with zipfile.ZipFile(data/"processed_train.zip") as archive:
        index=set(archive.namelist())
        for i in set().union(*map(set,sets.values())):
            for ext in ("wav","mp4"):
                assert f"processed_train/{i}.{ext}" in index
    return dict(seed=SEED,metadata_sha={n:file_sha(data/n) for n in ("meta_train.csv","meta_valid.csv")},
                split_speakers=groups,sets={g:[train[i] for i in ids] for g,ids in sets.items()},
                alignment_preflight=preflight,provenance=dict(official_pretraining_overlap="unknown",
                    historical_495_not_independent=True,license="Chinese-LiPS noncommercial research only"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    result=make(a.data)
    out=json.dumps(result,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():
        if a.out.read_text()!=out: raise ValueError("immutable manifest changed")
    else:
        tmp=a.out.with_suffix(".tmp");tmp.write_text(out);tmp.replace(a.out)
    print(json.dumps(dict(manifest_sha=digest(out),speakers={g:len(x) for g,x in result["split_speakers"].items()},
        clips={g:len(x) for g,x in result["sets"].items()},alignment_preflight=len(result["alignment_preflight"]),
        chars={g:sum(x["chars"] for x in a) for g,a in result["sets"].items()})))
if __name__=="__main__": main()
