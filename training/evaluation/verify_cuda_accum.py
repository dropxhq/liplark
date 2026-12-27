"""Independent gradient accumulation scoring and checkpoint provenance audit."""
import argparse
import collections
import hashlib
import json
import pathlib
import statistics
from training.evaluation.cuda_accum_eval import checkpoint_metadata,rows_for
from training.evaluation.verify_cuda_cif_query import boot
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import edit_distance,normalize
from training.evaluation.ctc_qwen_beam import repeated_character_excess
from training.experiments.recrop_scale_ctc import write

def load(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=pathlib.Path,required=True)
    a=p.parse_args()
    r=a.run
    import torch
    torch.set_num_threads(2)
    done=load(r/"internal-complete.json")
    cfg=done["config"]
    assert done["state"]=="complete" and done["count"]==362 and cfg["eval_precision"]=="fp32"
    assert cfg["beta"]==.3 and cfg["width"]==4 and cfg["k"]==16 and cfg["max_decode"]==96 and cfg["penalty"]==0
    files,train_results,common=checkpoint_metadata(r,cfg["arm"],cfg["train_precision"])
    assert cfg["checkpoints"]==[sha(p) for p in files] and cfg["initial_sha"]==train_results[0]["initial_sha"]
    assert common["visual_sha"]==cfg["visual_sha"] and common["model_sha"]==cfg["model_sha"]
    inner=r.parent/"repetition-grounding-20261227"
    rows,fr,*_=rows_for(inner,cfg)
    groups=collections.defaultdict(list)
    out=r/"internal"
    assert len(list(out.glob("*.json")))==len(rows)==362
    for x in rows:
        i=x["index"]
        z=load(out/f'{x["condition"]}-{i:04d}.json')
        assert z["config"]==cfg and z["index"]==i and z["id"]==x["id"] and z["condition"]==x["condition"]
        assert z["ref_sha"]==hashlib.sha256(x["ref"].encode()).hexdigest() and z["feature_sha"]==fr[i]["feature_sha"]==sha(inner/"internal-features"/f"{i:04d}.pt")
        arms=z["arms"]
        assert len(arms)==3 and len({v["visual_tokens"] for v in arms})==1
        for y in arms:
            assert y["pred"]==normalize(y["pred"]) and y["edits"]==edit_distance(x["ref"],y["pred"]) and y["repeat_excess"]==repeated_character_excess(y["pred"]) and y["seconds"]>=0
        groups[x["condition"]].append((x,arms))
    scores={}
    for k,v in groups.items():
        nchar=sum(len(x["ref"]) for x,_ in v)
        scores[k]=[]
        for n in range(3):
            w=[y[n] for _,y in v]
            e=sum(j["edits"] for j in w)
            scores[k].append(dict(n=len(w),chars=nchar,edits=e,cer=(100*e/nchar if nchar else None),unfinished=sum(not j["finished"] for j in w),nonempty=sum(bool(j["pred"]) for j in w),median_s=statistics.median(j["seconds"] for j in w),repeat_excess=sum(j["repeat_excess"] for j in w)))
    real=scores["real"]
    comparisons=[]
    for j in (1,2):
        gain=real[0]["cer"]-real[j]["cer"]
        ci,improved=boot(groups["real"],0,j)
        gate=gain>=1 and ci[0]>0 and scores["still"][j]["nonempty"]==0 and real[j]["unfinished"]<=real[0]["unfinished"]
        comparisons.append(dict(k=(2,4)[j-1],gain_pp=gain,paired_speaker_ci=ci,speakers_improved=improved,gate=gate))
    # Check against the already verified, same-device incumbent instead of another GPU run.
    inc=load(r.parent/"cif-query-20261227/cuda-verified-summary.json")
    assert inc["state"]=="verified" and inc["config"]["manifest_sha"]==cfg["manifest_sha"] and inc["config"]["feature_sha"]==cfg["feature_sha"] and inc["config"]["model_sha"]==cfg["model_sha"] and inc["config"]["visual_sha"]==cfg["visual_sha"]
    result=dict(state="verified",scores=scores,comparisons=comparisons,incumbent_same_device=inc["scores"]["real"][0],train_results=train_results,config=cfg)
    write(r/"verified-summary.json",result)
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
