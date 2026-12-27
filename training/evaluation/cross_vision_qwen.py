"""Exp51 crossed visual inputs and CTC posterior sources; no training."""
import argparse,importlib.util,json,os,pathlib,time,resource,hashlib
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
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
    source=a.run.parent/"crop-parity-fixed647-20261225";rfm=source/"recrop-feature-manifest.json";fmanifest=json.loads(rfm.read_text());fmh=sha(rfm)
    verified=json.loads((source/"feature-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["feature_manifest_sha"]==fmh
    fr={r["index"]:r for r in fmanifest["rows"]};assert len(fr)==647 and set(fr)=={x["index"] for x in rows}
    qdir=root/"balanced-scale-8192-20261223";bridge_path=qdir/"control_final.pt";tok_path=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth"
    assert sha(bridge_path)==pr["bridge_sha"] and sha(tok_path)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"]
    native_state=torch.load(native,map_location="cpu",weights_only=True,mmap=True);weight=native_state["ctc.ctc_lo.weight"].clone().float();bias=native_state["ctc.ctc_lo.bias"].clone().float();del native_state
    pm=a.run/"pilot-manifest.json";audit=json.loads(pm.read_text());assert sha(pm)=="b42b8f1a04641457bc5a8e5da3a49f49096c2de50f7c6608b43796753f025bc0" and audit["source_sha"]==mh and audit["features_sha"]==fmh
    ids=set(audit["real"]+audit["shuffled"]+audit["still"]);assert len(ids)==49
    cd=json.loads((a.run/"candidate.json").read_text());p=root/"visual-long-scale-20261226/B-visual-final.pt";assert sha(p)==cd["candidate_sha"];nc=torch.load(p,map_location="cpu",weights_only=True);nw=nc["head"]["weight"].float();nb=nc["head"]["bias"].float();del nc
    assert nw.shape==weight.shape and nb.shape==bias.shape
    from training.experiments.projector_copy_teacher import MODEL
    assert sha(root/"model/model.safetensors")==MODEL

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
    conf=dict(source_manifest_sha=mh,recrop_feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],tokenizer_sha=pr["qwen_tokenizer_sha"],beta=.3,width=4,k=16,steps=96,candidate_sha=cd["candidate_sha"],pilot_sha=sha(pm),model_sha=MODEL)
    def check():return guard(a.run)
    def decode(f,lp,r):
        assert f.ndim==3 and f.shape[0]==1 and f.shape[-1]==768 and lp.shape==(f.shape[1],len(m["chars"])) and torch.isfinite(lp).all()
        scorer=IncrementalPrefixScorer(lp.tolist())
        z=q.proj(bridge(f.float().to(device)));context=torch.cat((q.pre,z,q.suf),dim=1);peak={}
        def sample():
            for k,v in (("tensor_bytes",torch.mps.current_allocated_memory()),("driver_bytes",torch.mps.driver_allocated_memory())):peak[k]=max(peak.get(k,0),int(v))
        torch.mps.synchronize();torch.mps.empty_cache();sample();t=time.monotonic()
        b,stats=search(None,mapper,scorer,char_ids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,check,sample_memory=sample))
        torch.mps.synchronize();pred=q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else ""
        if b and not b.pending:assert normalize(pred)==normalize(b.text)
        pred=normalize(pred)
        return dict(beta=.3,pred=pred,tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,seconds=time.monotonic()-t,edits=edit_distance(r["ref"],pred),sampled_mps_peak=peak)

    resultdir=a.run/"results";resultdir.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            k=r["index"]
            if k not in ids:continue
            check();stem=f"{k:04d}";rec=fr[k];oldpath=source/"recrop-features"/(stem+".pt");newpath=a.run/"features"/(stem+".pt");meta=json.loads((a.run/"features"/(stem+".json")).read_text());rp=source/"qwen-recrop-results"/(stem+".json");baseline=json.loads(rp.read_text())["output"];dst=resultdir/(stem+".json")
            assert sha(oldpath)==rec["feature_sha"] and sha(newpath)==meta["feature_sha"] and meta["candidate_sha"]==cd["candidate_sha"] and meta["source_sha"]==rec["source_sha"]
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==conf and o["new_sha"]==sha(newpath) and o["baseline_sha"]==sha(rp);continue
            fo=torch.load(oldpath,map_location="cpu",weights_only=True)["f"];fn=torch.load(newpath,map_location="cpu",weights_only=True)["f"]
            assert fo.shape==fn.shape==(1,rec["frames"],768)
            lo=F.linear(fo.float(),weight,bias)[0].double().log_softmax(-1).float();ln=F.linear(fn.float(),nw,nb)[0].double().log_softmax(-1).float()
            def ctc(lp):
                ix=lp.argmax(-1).unique_consecutive().tolist();return normalize("".join(m["chars"][i] for i in ix if 0<i<len(m["chars"])-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
            assert ctc(lo)==rec["ctc_pred"] and ctc(ln)==meta["ctc_pred"]
            out={}
            for key,f,lp in (("A",fo,lo),("B",fo,ln),("C",fn,lo),("D",fn,ln)):
                o=decode(f,lp,r)
                if key=="A":assert not differences(o,baseline),(k,differences(o,baseline))
                out[key]=o
            write(dst,dict(index=k,id=r["id"],condition=r["condition"],ref_n=len(r["ref"]),ref_sha=hashlib.sha256(r["ref"].encode()).hexdigest(),config=conf,old_sha=rec["feature_sha"],new_sha=meta["feature_sha"],baseline_sha=sha(rp),ctc_old=ctc(lo),ctc_new=ctc(ln),arms=out))
            print("CROSS",len(list(resultdir.glob("*.json"))),k,[out[x]["edits"] for x in "ABCD"],flush=True);torch.mps.empty_cache()
        assert len(list(resultdir.glob("*.json")))==49
        print("COMPLETE",flush=True)
if __name__=="__main__":main()
