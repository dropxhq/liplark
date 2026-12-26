"""Exp47 frozen Exp39 audit on preregistered official test speakers."""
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
    audit=a.run/"audit-manifest.json";assert sha(audit)=="caabc1349d8fe019265b5a621a05d0ece6c8d2b0d912c97b7ef12751fe58770e"
    manifest=json.loads(audit.read_text());rfm=a.run/"feature-manifest.json";fmanifest=json.loads(rfm.read_text());fmh=sha(rfm)
    assert fmanifest["manifest_sha"]==sha(audit) and fmanifest["native_sha"]==pr["native_checkpoint_sha"] and fmanifest["enhanced_sha"]==pr["enhanced_checkpoint_sha"]
    fr={r["id"]:r for r in fmanifest["rows"]};assert len(fr)==42 and set(fr)=={x["id"] for x in manifest["audit"]}
    import csv
    with (a.run/"meta_test.csv").open(encoding="utf-8-sig",newline="") as file:texts={row["ID"]:normalize(row["TEXT"]) for row in csv.DictReader(file) if row["ID"] in fr}
    assert sha(a.run/"meta_test.csv")==manifest["meta_sha"]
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
    # Reuse frozen Exp39 old control exactly; new test has never chosen parameters.
    oldrun=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";resultdir=a.run/"results";resultdir.mkdir(exist_ok=True)
    with torch.inference_mode():
        r=next(x for x in rows if x["index"] in m["smoke"] and x["condition"]=="real")
        stem=f'{r["index"]:04d}';f=torch.load(oldrun/"recrop-features"/(stem+".pt"),map_location="cpu",weights_only=True)["f"]
        lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float();o=decode(f,lp,r)
        baseline=json.loads((oldrun/"qwen-recrop-results"/(stem+".json")).read_text())["output"];assert not differences(o,baseline)
        print("QWEN CONTROL",r["index"],flush=True)
        for j,r in enumerate(manifest["audit"]):
            check();ident=r["id"];rec=fr[ident];p=a.run/"features"/(ident+".pt");assert sha(p)==rec["feature_sha"]
            dst=resultdir/(ident+".json");text=texts[ident];assert hashlib.sha256(text.encode()).hexdigest()==r["ref_sha"]
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==conf and o["feature_sha"]==rec["feature_sha"] and o["ref_sha"]==r["ref_sha"];continue
            f=torch.load(p,map_location="cpu",weights_only=True);assert f["id"]==ident and f["f"].shape==(1,rec["frames"],768)
            lp=F.linear(f["f"].float(),weight,bias)[0].double().log_softmax(-1).float()
            ids=lp.argmax(-1).unique_consecutive().tolist()
            ctc=normalize("".join(m["chars"][i] for i in ids if 0<i<len(m["chars"])-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
            o=decode(f["f"],lp,{"ref":text});write(dst,dict(id=ident,speaker=r["speaker"],ref_sha=r["ref_sha"],ref_chars=len(text),feature_sha=rec["feature_sha"],missing=rec["missing"],frames=rec["frames"],config=conf,ctc=ctc,ctc_edits=edit_distance(text,ctc),output=o))
            print("TEST_AUDIT",j+1,ident,o["edits"],o["finished"],flush=True);torch.mps.empty_cache()
        assert len(list(resultdir.glob("*.json")))==42
        print("COMPLETE",flush=True)
if __name__=="__main__":main()
