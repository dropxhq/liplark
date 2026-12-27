"""Exp58: compare frozen old 8k vs 2k bridge under same raw-crop prefix fusion."""
import argparse,hashlib,importlib.util,json,os,pathlib,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.ctc_guided_temporal_warp import choose
from training.experiments.recrop_scale_ctc import write
from training.experiments.projector_copy_teacher import MODEL
EXPANDED="c77482b3c34ba5c644ea7df26fbbd75d0c1a852eadb9f40965d921ddf51e65d6"
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";mf=root/"ctc-prefix-fusion-20261224/manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pr=m["provenance"];rows=m["rows"];source=a.run.parent/"crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fmh=sha(fm);assert fmh=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
    fr={r["index"]:r for r in json.loads(fm.read_text())["rows"]};assert len(fr)==647
    qdir=root/"balanced-scale-8192-20261223";tok=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth";paths=[qdir/"control_final.pt",qdir/"expanded_final.pt"]
    assert sha(paths[0])==pr["bridge_sha"] and sha(paths[1])==EXPANDED and sha(tok)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"] and sha(root/"model/model.safetensors")==MODEL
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
    models=[]
    for path,label in zip(paths,("control","expanded")):
        bridge=Bridge();ck=torch.load(path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]==label;bridge.load_state_dict(ck["bridge"],strict=True);del ck
        assert sum(v.numel() for v in bridge.parameters())==3285888;models.append(bridge.eval().requires_grad_(False).to(device))
    mapper=ByteLevelTokens(json.loads(tok.read_text()));charids={c:i for i,c in enumerate(m["chars"])}
    cfg=dict(manifest_sha=mh,feature_sha=fmh,control_sha=pr["bridge_sha"],expanded_sha=EXPANDED,model_sha=MODEL,beta=.3,width=4,k=16,max_decode=96)
    pilot=set(choose(rows));assert len(pilot)==49
    out=a.run/"results";out.mkdir(exist_ok=True)
    def decode(model,f,lp,row):
        z=q.proj(model(f));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();t=time.monotonic()
        beam,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(a.run)))
        torch.mps.synchronize();pred=normalize(q.tok.decode(list(beam.tokens),skip_special_tokens=True) if beam else "")
        if beam and not beam.pending:assert pred==normalize(beam.text)
        return dict(beta=.3,pred=pred,tokens=list(beam.tokens) if beam else [],finished=bool(beam and beam.finished),exhausted=beam is None,incomplete_utf8=bool(beam and beam.pending),stats=stats,edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-t)
    with torch.inference_mode():
        for r in rows:
            if not a.full and r["index"] not in pilot:continue
            guard(a.run);k=r["index"];rec=fr[k];stem=f"{k:04d}";bp=source/"qwen-recrop-results"/(stem+".json");base=json.loads(bp.read_text());assert base["feature_sha"]==rec["feature_sha"] and base["ref_sha"]==hashlib.sha256(r["ref"].encode()).hexdigest()
            dst=out/(stem+".json")
            if dst.exists():
                old=json.loads(dst.read_text());assert old["config"]==cfg and old["baseline_sha"]==sha(bp);continue
            fp=source/"recrop-features"/(stem+".pt");assert sha(fp)==rec["feature_sha"];f=torch.load(fp,map_location="cpu",weights_only=True)["f"];lp=F.linear(f.float(),w,b)[0].double().log_softmax(-1).float();x=f.float().to(device)
            control=decode(models[0],x,lp,r);assert not differences(control,base["output"]),(k,differences(control,base["output"]))
            new=decode(models[1],x,lp,r)
            write(dst,dict(config=cfg,index=k,id=r["id"],condition=r["condition"],ref_n=len(r["ref"]),baseline_sha=sha(bp),feature_sha=rec["feature_sha"],control=control,output=new))
            print("REPLAY",len(list(out.glob("*.json"))),k,control["edits"],new["edits"],new["finished"],flush=True);torch.mps.empty_cache()
    assert len(list(out.glob("*.json")))==(647 if a.full else 49)
if __name__=="__main__":main()
