"""Exp57 decode matched train clips with exact frozen Exp39 Qwen/CTC, and replay C audit."""
import argparse,csv,hashlib,importlib.util,json,os,pathlib,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.domain_diagnostic_features import MANIFEST
from training.experiments.projector_copy_teacher import MODEL
from training.experiments.recrop_scale_ctc import write
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224/manifest.json";mp=a.run/"manifest.json";assert sha(mp)==MANIFEST;m=json.loads(mp.read_text());assert sha(ref)==m["reference_sha"];meta=json.loads(ref.read_text());pr=meta["provenance"];chars=meta["chars"]
    qdir=root/"balanced-scale-8192-20261223";path=qdir/"control_final.pt";tok=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth"
    assert sha(path)==pr["bridge_sha"] and sha(tok)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"] and sha(root/"model/model.safetensors")==MODEL
    ns=torch.load(native,map_location="cpu",weights_only=True,mmap=True);w=ns["ctc.ctc_lo.weight"].clone().float();b=ns["ctc.ctc_lo.bias"].clone().float();del ns
    sp=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py");q=importlib.util.module_from_spec(sp);sp.loader.exec_module(q);assert not any(x.requires_grad for x in q.model.parameters())
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,f):
            n=f.shape[1]*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(f)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
    bridge=Bridge();ck=torch.load(path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.eval().requires_grad_(False).to(device)
    mapper=ByteLevelTokens(json.loads(tok.read_text()));charids={c:i for i,c in enumerate(chars)}
    wanted={tr[k]["id"] for tr in m["triples"] for k in "AB"};assert len(wanted)==110
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==wanted
    dev=a.run.parent/"crop-parity-fixed647-20261225";fm=dev/"recrop-feature-manifest.json";assert sha(fm)==m["feature_sha"];fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]};refs={x["index"]:x["ref"] for x in meta["rows"]}
    out=a.run/"results";out.mkdir(exist_ok=True)
    def decode(f,t):
        lp=F.linear(f.float(),w,b)[0].double().log_softmax(-1).float();assert torch.isfinite(lp).all()
        ix=lp.argmax(-1).unique_consecutive().tolist();ctc=normalize("".join(chars[i] for i in ix if 0<i<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
        z=q.proj(bridge(f.float().to(device)));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();tm=time.monotonic()
        beam,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(a.run)))
        torch.mps.synchronize();pred=normalize(q.tok.decode(list(beam.tokens),skip_special_tokens=True) if beam else "")
        if beam and not beam.pending:assert pred==normalize(beam.text)
        res=dict(beta=.3,pred=pred,tokens=list(beam.tokens) if beam else [],finished=bool(beam and beam.finished),exhausted=beam is None,incomplete_utf8=bool(beam and beam.pending),stats=stats,seconds=time.monotonic()-tm,edits=edit_distance(t,pred))
        return ctc,res
    with torch.inference_mode():
        checkedsp=set()
        for tr in m["triples"]:
            for arm in "ABC":
                guard(a.run);r=tr[arm];stem=f'{tr["pair"]:03d}-{arm}';dst=out/(stem+".json")
                t=texts[r["id"]] if arm!="C" else refs[r["index"]];assert len(t)==r["ref_chars"] and hashlib.sha256(t.encode()).hexdigest()==r["ref_sha"]
                if dst.exists():
                    o=json.loads(dst.read_text());assert o["manifest_sha"]==MANIFEST and o["id"]==r["id"] and o["ref_sha"]==r["ref_sha"]
                    if arm=="C" and o["replayed"]:checkedsp.add(r["speaker"])
                    continue
                if arm!="C":
                    fp=a.run/"features"/(stem+".pt");fmeta=json.loads((a.run/"features"/(stem+".json")).read_text());assert sha(fp)==fmeta["feature_sha"] and fmeta["source_sha"]==r["npz_sha"] and fmeta["manifest_sha"]==MANIFEST
                    obj=torch.load(fp,map_location="cpu",weights_only=True);assert obj["id"]==r["id"] and obj["source_sha"]==r["npz_sha"] and obj["manifest_sha"]==MANIFEST;f=obj["f"];assert f.shape==(1,r["frames"],768)
                    ctc,res=decode(f,t);assert ctc==fmeta["ctc_pred"];feature_sha=sha(fp);replayed=False;baseline_sha=None
                else:
                    row=fr[r["index"]];fp=dev/"recrop-features"/f'{r["index"]:04d}.pt';bp=dev/"qwen-recrop-results"/f'{r["index"]:04d}.json';base=json.loads(bp.read_text());assert sha(fp)==row["feature_sha"]==r["feature_sha"]==base["feature_sha"] and base["ref_sha"]==r["ref_sha"] and row["source_sha"]==r["npz_sha"] and row["ctc_pred"]==r["historical_ctc"]
                    ctc=row["ctc_pred"];res=base["output"];feature_sha=sha(fp);baseline_sha=sha(bp);replayed=r["speaker"] not in checkedsp
                    if replayed:
                        c,resnew=decode(torch.load(fp,map_location="cpu",weights_only=True)["f"],t);assert c==ctc and not differences(resnew,res);checkedsp.add(r["speaker"])
                write(dst,dict(manifest_sha=MANIFEST,id=r["id"],arm=arm,pair=tr["pair"],speaker=r["speaker"],ref_sha=r["ref_sha"],ref_chars=len(t),feature_sha=feature_sha,baseline_sha=baseline_sha,replayed=replayed,ctc_pred=ctc,ctc_edits=edit_distance(t,ctc),output=res))
                print("DECODE",stem,res["edits"],res["finished"],flush=True);torch.mps.empty_cache()
    assert len(checkedsp)==11 and len(list(out.glob("*.json")))==165
if __name__=="__main__":main()
