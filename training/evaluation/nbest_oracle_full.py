"""Exp48 N-best coverage audit: same frozen Qwen and visual CTC; compare final beam candidates."""
import argparse,importlib.util,json,os,pathlib,time,resource,hashlib
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_qwen_beam import ByteLevelTokens
from training.evaluation.ctc_qwen_nbest import search_nbest
from training.evaluation.ctc_prefix import fused_score
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import checked_reference,differences,CONFIG
from training.evaluation.ctc_prefix_experiment import sha

def write(p,o):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(o,ensure_ascii=False));tmp.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";mf=ref/"manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pr=m["provenance"];rows=m["rows"];assert len(rows)==647
    source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225"
    rfm=source/"recrop-feature-manifest.json";fmanifest=json.loads(rfm.read_text());fmh=sha(rfm)
    verified=json.loads((source/"feature-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["feature_manifest_sha"]==fmh
    fr={r["index"]:r for r in fmanifest["rows"]};assert len(fr)==647 and set(fr)=={x["index"] for x in rows}
    am=a.run/"audit-manifest.json";assert sha(am)=="6463fa5e301dede8b8a7b8eaeeb4f9464dd13750d5264c291af2554716089baf"
    audit=json.loads(am.read_text());assert audit["manifest_sha"]==mh and len(audit["real"])==99 and len(audit["negative"])==16
    pilot_ids=set(audit["real"]+audit["negative"])
    ids={r["index"] for r in rows}-pilot_ids
    assert len(ids)==532 and json.loads((a.run/"audit-verified-summary.json").read_text())["state"]=="verified"
    qdir=root/"balanced-scale-8192-20261223";bridge_path=qdir/"control_final.pt";tok_path=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth"
    assert sha(bridge_path)==pr["bridge_sha"] and sha(tok_path)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"]
    native_state=torch.load(native,map_location="cpu",weights_only=True,mmap=True);weight=native_state["ctc.ctc_lo.weight"].clone().float();bias=native_state["ctc.ctc_lo.bias"].clone().float();del native_state
    spec=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py");q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);assert not any(x.requires_grad for x in q.model.parameters())
    guard(a.run)
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,x):
            n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
            return self.out(x+self.ff(x))
    bridge=Bridge();ck=torch.load(bridge_path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck
    assert sum(v.numel() for v in bridge.parameters())==3285888
    bridge.eval().requires_grad_(False).to(device)
    mapper=ByteLevelTokens(json.loads(tok_path.read_text()));char_ids={c:i for i,c in enumerate(m["chars"])}
    from training.experiments.projector_copy_teacher import MODEL
    assert sha(root/"model/model.safetensors")==MODEL
    conf=dict(source_manifest_sha=mh,recrop_feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],tokenizer_sha=pr["qwen_tokenizer_sha"],model_sha=MODEL,beta=.3,widths=[4,12],k=16,steps=96,audit_manifest_sha=sha(am))
    def check():return guard(a.run)
    def decode(f,lp,r,width):
        assert f.ndim==3 and f.shape[0]==1 and f.shape[-1]==768 and lp.shape==(f.shape[1],len(m["chars"])) and torch.isfinite(lp).all()
        scorer=IncrementalPrefixScorer(lp.tolist());z=q.proj(bridge(f.float().to(device)));context=torch.cat((q.pre,z,q.suf),dim=1)
        torch.mps.synchronize();torch.mps.empty_cache();t=time.monotonic()
        beams,stats=search_nbest(None,mapper,scorer,char_ids,q.stop_ids,beta=.3,beam_width=width,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,check))
        torch.mps.synchronize();elapsed=time.monotonic()-t
        candidates=[]
        for b in beams:
            pred=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True))
            if not b.pending:assert pred==normalize(b.text)
            candidates.append(dict(pred=pred,tokens=list(b.tokens),finished=b.finished,incomplete_utf8=bool(b.pending),exhausted=False,edits=edit_distance(r["ref"],pred),score=fused_score(b.log_qwen,b.state,.3,eos=b.finished),qwen_logp=b.log_qwen))
        assert candidates
        top=dict(candidates[0],beta=.3,stats=stats,seconds=elapsed)
        return dict(top=top,candidates=candidates)
    out=a.run/"full-extra-results";out.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            if r["index"] not in ids:continue
            check();k=r["index"];stem=f"{k:04d}";rec=fr[k];p=source/"recrop-features"/(stem+".pt");assert sha(p)==rec["feature_sha"]
            rp=source/"qwen-recrop-results"/(stem+".json");baseline=json.loads(rp.read_text())["output"];dst=out/(stem+".json")
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==conf and o["baseline_sha"]==sha(rp) and o["feature_sha"]==rec["feature_sha"];continue
            f=torch.load(p,map_location="cpu",weights_only=True)["f"];lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float()
            a4=dict(top=baseline)
            a12=decode(f,lp,r,12)
            write(dst,dict(index=k,id=r["id"],condition=r["condition"],ref_n=len(r["ref"]),config=conf,baseline_sha=sha(rp),feature_sha=rec["feature_sha"],a4=a4,a12=a12))
            print("FULL NBEST",len(list(out.glob("*.json"))),k,a4["top"]["edits"],a12["top"]["edits"],len(a12["candidates"]),flush=True);torch.mps.empty_cache()
        assert len(list(out.glob("*.json")))==532
        print("COMPLETE",flush=True)
if __name__=="__main__":main()
