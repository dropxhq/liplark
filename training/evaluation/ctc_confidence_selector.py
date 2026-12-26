"""Experiment 35: clip-level confidence selector using immutable decoded candidates.

An exploratory, leave-one-speaker-out retrospective diagnostic, NOT an independent
test or token-level dynamic fusion. No model loaded, no audio, no new decoding.
"""
import argparse, collections, json, math, statistics
from pathlib import Path
from .ctc_prefix_experiment import sha, atomic_json
from .prefix_kv_audit import checked_reference
from .cer import edit_distance
from training.experiments.paired_visual_ctc import evaluate_guard, resource_snapshot

MANIFEST="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
THRESHOLDS=tuple(i/10 for i in range(11))+(1.1,)
def beta(confidence, threshold):
    return .3 if confidence>=threshold else .1

def choose(fit):
    # Predeclared family: low-confidence -> weaker CTC, high -> stronger.
    # Ties prefer threshold closest to always .3.
    return min(THRESHOLDS,key=lambda t:(sum(r["arms"][str(beta(r["confidence"],t))]["edits"] for r in fit),t))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference",type=Path,required=True);p.add_argument("--run",type=Path,required=True);a=p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    assert a.run.resolve()!=a.reference.resolve() and a.reference.resolve() not in a.run.resolve().parents
    assert sha(a.reference/"manifest.json")==MANIFEST
    m=json.loads((a.reference/"manifest.json").read_text())
    assert collections.Counter(r["condition"] for r in m["rows"])=={"real":495,"still":64,"shuffled":88}
    import torch
    torch.set_num_threads(2)
    result=[]
    for i,r in enumerate(m["rows"]):
        if i%32==0:evaluate_guard(resource_snapshot(a.run))
        filename=f'{r["index"]:04d}'
        pred_path=a.reference/"full"/(filename+".json")
        old=checked_reference(MANIFEST,r,json.loads(pred_path.read_text()))
        post_path=a.reference/"ctc_logprobs"/(filename+".pt")
        c=torch.load(post_path,weights_only=True,map_location="cpu")
        assert c["index"]==r["index"] and c["manifest_sha"]==MANIFEST and c["feature_sha"]==r["feature_sha"]
        l=c["log_probs"].float()
        assert l.ndim==2 and l.shape[1]==len(m["chars"]) and torch.isfinite(l).all()
        assert torch.allclose(l.logsumexp(-1),torch.zeros(l.shape[0]),atol=1e-4)
        v,idx=l.max(-1);active=idx!=0
        confidence=float(v[active].exp().mean()) if bool(active.any()) else 0.
        assert math.isfinite(confidence) and 0<=confidence<=1.00001
        arms={str(arm["beta"]):{k:arm[k] for k in ("pred","edits","finished","exhausted","incomplete_utf8")} for arm in old["arms"] if arm["beta"] in (.1,.3)}
        assert len(arms)==2
        result.append(dict(index=r["index"],speaker=r["id"].split("_")[0],condition=r["condition"],chars=len(r["ref"]),confidence=confidence,active_frames=int(active.sum()),frames=l.shape[0],ref_sha=sha(pred_path),posterior_sha=sha(post_path),arms=arms))
    real=[r for r in result if r["condition"]=="real"]
    speakers=sorted({r["speaker"] for r in real})
    assert len(speakers)==11 and sum(r["chars"] for r in real)==19730
    thresholds={s:choose([r for r in real if r["speaker"]!=s]) for s in speakers}
    # Negative examples have source speaker in the same speaker fold; no
    # condition/ground-truth signal is used in beta selection.
    assert {r["speaker"] for r in result}-set(thresholds)=={"still"}
    thresholds["still"]=choose(real) # three synthetic stills have no source speaker
    def summarize(rows,mode):
        arms=[r["arms"][str(beta(r["confidence"],thresholds[r["speaker"]]))] if mode=="dynamic" else r["arms"][mode] for r in rows]
        chars=sum(r["chars"] for r in rows);edits=sum(a["edits"] for a in arms)
        return dict(clips=len(rows),chars=chars,edits=edits,cer=100*edits/chars if chars else None,nonempty=sum(bool(a["pred"]) for a in arms),no_eos=sum(not a["finished"] for a in arms),exhausted=sum(a["exhausted"] for a in arms),incomplete_utf8=sum(a["incomplete_utf8"] for a in arms))
    def report(rows):
        return {mode:summarize(rows,mode) for mode in ("0.1","0.3","dynamic")}
    for r in result:r["selected_beta"]=beta(r["confidence"],thresholds[r["speaker"]])
    out=dict(manifest=MANIFEST,rule="mean maximum nonblank-winning frame posterior, 0 if none; beta .1 below threshold, else .3",threshold_candidates=THRESHOLDS,threshold_by_held_out_speaker=thresholds,groups={k:report([r for r in result if r["condition"]==k]) for k in ("real","still","shuffled")},speakers={s:report([r for r in real if r["speaker"]==s]) for s in speakers},chosen={str(k):sum(r["selected_beta"]==k for r in real) for k in (.1,.3)},oracle_edits=sum(min(a["edits"] for a in r["arms"].values()) for r in real))
    out["synthetic_safety_all_folds"]={str(t):sum(bool(r["arms"][str(beta(r["confidence"],t))]["pred"]) for r in result if r["speaker"]=="still") for t in sorted(set(thresholds.values()))}
    out["macro"]={mode:statistics.mean(x[mode]["cer"] for x in out["speakers"].values()) for mode in ("0.1","0.3","dynamic")}
    assert out["groups"]["real"]["0.3"]["edits"]==11376 and out["groups"]["real"]["0.1"]["edits"]==11767
    atomic_json(a.run/"rows.json",result);atomic_json(a.run/"summary.json",out)
    print(json.dumps({k:v for k,v in out.items() if k!="speakers"},ensure_ascii=False))
if __name__=="__main__":main()
