"""Exp39 final Qwen-ASR decoder, fixed historical beta .3 and independent result files."""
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
    rfm=a.run/"recrop-feature-manifest.json";fmanifest=json.loads(rfm.read_text());fmh=sha(rfm)
    verified=json.loads((a.run/"feature-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["feature_manifest_sha"]==fmh
    fr={r["index"]:r for r in fmanifest["rows"]};assert len(fr)==647 and set(fr)=={x["index"] for x in rows}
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
    conf=dict(source_manifest_sha=mh,recrop_feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],tokenizer_sha=pr["qwen_tokenizer_sha"],beta=.3,width=4,k=16,steps=96)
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
    old=root/"warm2a-logit-kd-20261223/enhanced_features"
    auditdir=a.run/"qwen-official-smoke";auditdir.mkdir(exist_ok=True)
    resultdir=a.run/"qwen-recrop-results";resultdir.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            if r["index"] not in m["smoke"]:continue
            check();stem=f'{r["index"]:04d}';oldpath=old/(stem+".pt");dst=auditdir/(stem+".json");rp=ref/"full"/(stem+".json")
            reference=checked_reference(mh,r,json.loads(rp.read_text()))["arms"][2]
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==conf and o["reference_sha"]==sha(rp) and not differences(o["output"],reference);continue
            assert sha(oldpath)==r["feature_sha"];f=torch.load(oldpath,map_location="cpu",weights_only=True)["f"];c=torch.load(ref/"ctc_logprobs"/(stem+".pt"),map_location="cpu",weights_only=True);assert c["feature_sha"]==r["feature_sha"] and c["manifest_sha"]==mh
            o=decode(f,c["log_probs"],r);assert not differences(o,reference),(r["index"],differences(o,reference))
            write(dst,dict(index=r["index"],config=conf,reference_sha=sha(rp),output=o));print("OFFICIAL SMOKE",r["index"],flush=True)
        assert len(list(auditdir.glob("*.json")))==15
        print("OFFICIAL SMOKE PASSED",flush=True)
        for j,r in enumerate(rows):
            check();stem=f'{r["index"]:04d}';rec=fr[r["index"]];path=a.run/"recrop-features"/(stem+".pt");dst=resultdir/(stem+".json")
            assert (rec["id"],rec["tag"],rec["condition"])==(r["id"],r["tag"],r["condition"]) and sha(path)==rec["feature_sha"]
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==conf and o["feature_sha"]==rec["feature_sha"] and o["output"]["edits"]==edit_distance(r["ref"],o["output"]["pred"]);continue
            f=torch.load(path,map_location="cpu",weights_only=True);assert f["source_sha"]==rec["source_sha"] and f["index"]==r["index"] and f["f"].shape==(1,rec["frames"],768)
            lp=F.linear(f["f"].float(),weight,bias)[0].double().log_softmax(-1).float()
            idx=lp.argmax(-1).unique_consecutive().tolist();pred=normalize("".join(m["chars"][i] for i in idx if 0<i<len(m["chars"])-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "));assert pred==rec["ctc_pred"]
            o=decode(f["f"],lp,r);write(dst,dict(index=r["index"],id=r["id"],condition=r["condition"],tag=r["tag"],n=len(r["ref"]),ref_sha=hashlib.sha256(r["ref"].encode()).hexdigest(),feature_sha=rec["feature_sha"],missing=rec["missing"],frames=rec["frames"],config=conf,output=o,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            print("RECROP",j+1,r["index"],o["edits"],o["finished"],round(o["seconds"],3),flush=True);del f,lp;torch.mps.empty_cache()
        assert len(list(resultdir.glob("*.json")))==647
        print("COMPLETE",flush=True)
if __name__=="__main__":main()
