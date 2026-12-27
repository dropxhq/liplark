"""Exp55: preflight teacher reliability, no dev/test or audio model loading."""
import argparse,json,os,pathlib,collections
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    import torch,numpy as np
    torch.set_num_threads(2)
    root=a.data/"qwen-asr-vision";src=a.run.parent/"variable-cif-20261226/train-manifest.json"
    assert sha(src)=="3d4a2890c229b296b059bbd5bbcb1e2027d4ce0319bad6d3cdd75944ae02b4c6"
    m=json.loads(src.read_text());sp=root/"speaker-invariant-20261225/manifest.json";assert sha(sp)==m["split_manifest"]=="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
    fit=set(json.loads(sp.read_text())["split_speakers"]["fit"])
    real=[x for x in m["rows"] if x["row"]["condition"]=="real"];assert len(real)==512 and all(x["row"]["id"].split("_")[0] in fit for x in m["rows"])
    import sys;sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(root/"model/tokenizer.json"))
    from training.evaluation.cer import normalize
    correct=[];probs=[];rows=[]
    for x in real:
        guard(a.run);r=x["row"];fp=root/x["teacher"];assert sha(fp)==x["teacher_sha"] and sha(root/x["feature"])==x["feature_sha"]
        t=torch.load(fp,map_location="cpu",weights_only=True);ids=t["ids"];top=t["top"];p=t["p"]
        assert t["id"]==r["id"] and t["index"]==r["index"] and ids.tolist()[:-1]==tok.encode(normalize(r["ref"]),add_special_tokens=False).ids
        assert top.shape==(len(ids),64) and p.shape==(len(ids),65) and torch.allclose(p.sum(-1),torch.ones(len(ids)),atol=1e-4) and torch.isfinite(p).all() and (p>=0).all() and (top.sort(-1).values.diff(dim=-1)>0).all()
        match=top==ids[:,None];p_ref=(p[:,:64]*match).sum(-1) # omitted reference probability is unknown, use zero lower bound
        top_hit=top.gather(-1,p[:,:64].argmax(-1,keepdim=True))[:,0]==ids
        s=p_ref[:-1].tolist();h=top_hit[:-1].tolist();assert len(s)>0
        probs.extend(s);correct.extend(h)
        rows.append(dict(index=r["index"],n=len(s),top1=int(sum(h)),mean_p=float(np.mean(s)),ref_missing=int((~match[:-1].any(-1)).sum())))
    prob=np.array(probs);hit=np.array(correct);summary=dict(state="verified",source_sha=sha(src),nclips=len(rows),n_tokens=len(prob),top1=float(hit.mean()),p_ref_lower_quantiles=np.quantile(prob,[0,.1,.25,.5,.75,.9,1]).tolist(),lt_point2=float((prob<.2).mean()),ref_missing=sum(x["ref_missing"] for x in rows),rows=rows)
    # Pre-registered criterion: at least 5% low-confidence (<.2) or top-1 non-reference.
    summary["candidate"]=summary["lt_point2"]>=.05 or summary["top1"]<=.95
    (a.run/"audit.json").write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()
