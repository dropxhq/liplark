"""Exp41: fixed-budget monotone CTC-activity resampling (not learned CIF).
Frozen Exp39 recrop features and Qwen decoder; no text/target length input.
"""
import argparse,collections,hashlib,importlib.util,json,os,pathlib,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.prefix_kv_audit import differences

def choose(rows):
    by=collections.defaultdict(list)
    for r in rows:
        if r["condition"]=="real":by[r["id"].split("_")[0]].append(r["index"])
    assert len(by)==11 and all(len(v)==45 for v in by.values())
    real=[i for sp in sorted(by) for i in sorted(by[sp])[:3]]
    shuffled=[r["index"] for r in rows if r["condition"]=="shuffled"][:8]
    still=[r["index"] for r in rows if r["condition"]=="still" and r["id"] not in ("still_01","still_02","still_03")][:5]+[r["index"] for r in rows if r["id"] in ("still_01","still_02","still_03")]
    selected=real+shuffled+still;assert len(selected)==49 and len(set(selected))==49
    return selected

def warp_positions(lp,n,mix):
    """Piecewise CDF on per-frame cell widths. Reference text never enters."""
    import torch
    from torch.nn import functional as F
    t=lp.shape[0];assert t>0 and n>0
    salience=(1-lp[:,0].double().exp()).clamp(0,1)
    smooth=F.avg_pool1d(salience[None,None],kernel_size=5,stride=1,padding=2,count_include_pad=False)[0,0]
    if float(smooth.mean())<1e-6 or mix==0:return ((torch.arange(n,dtype=torch.float64)+.5)*t/n-.5).clamp(0,t-1)
    density=(smooth/smooth.mean()).clamp(.0,3.)
    density=density/density.mean()
    weights=(1-mix)+mix*density;assert float(weights.min())>=1-mix-1e-8
    cdf=torch.cat((torch.zeros(1,dtype=torch.float64),weights.cumsum(0)))
    q=(torch.arange(n,dtype=torch.float64)+.5)*cdf[-1]/n
    cell=(torch.searchsorted(cdf,q,right=True)-1).clamp(0,t-1)
    x=(cell.double()+(q-cdf[cell])/weights[cell]-.5).clamp(0,t-1)
    assert torch.isfinite(x).all() and bool((x[1:]>=x[:-1]).all())
    return x

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--full",action="store_true");a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    a.run.mkdir(exist_ok=True,parents=True);guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";mf=ref/"manifest.json";mh=sha(mf);assert mh=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271"
    m=json.loads(mf.read_text());pr=m["provenance"];rows=m["rows"];source=a.data/"raw-face-20261225/crop-parity-fixed647-20261225";fm=source/"recrop-feature-manifest.json";fmh=sha(fm);assert fmh=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
    best=json.loads((source/"qwen-verified-summary.json").read_text());assert best["state"]=="verified" and best["manifest_sha"]==mh and best["recrop_feature_manifest_sha"]==fmh and best["metrics"]["real"]["new"]["edits"]==10575
    fr={r["index"]:r for r in json.loads(fm.read_text())["rows"]};assert len(fr)==647
    qdir=root/"balanced-scale-8192-20261223";bridge_path=qdir/"control_final.pt";tok_path=root/"model/tokenizer.json";native=a.data/"cnvsrc2025-multi.pth";assert sha(bridge_path)==pr["bridge_sha"] and sha(tok_path)==pr["qwen_tokenizer_sha"] and sha(native)==pr["native_checkpoint_sha"]
    from training.experiments.projector_copy_teacher import MODEL
    assert sha(root/"model/model.safetensors")==MODEL
    ns=torch.load(native,map_location="cpu",weights_only=True,mmap=True);weight=ns["ctc.ctc_lo.weight"].clone().float();bias=ns["ctc.ctc_lo.bias"].clone().float();del ns
    spec=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py");q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);assert not any(x.requires_grad for x in q.model.parameters())
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,f,lp,mix):
            t=f.shape[1];n=t*4;n=(n//100)*13+(n%100+7)//8
            y=self.inp(self.norm(f))
            if mix==0:x=F.interpolate(y.transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2)
            else:
                pos=warp_positions(lp,n,mix);lo=pos.floor().long();hi=(lo+1).clamp(max=t-1);w=(pos-lo).float().to(device)[None,:,None]
                x=y.index_select(1,lo.to(device))*(1-w)+y.index_select(1,hi.to(device))*w
            x=x+self.conv(x.transpose(1,2)).transpose(1,2);i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
            return self.out(x+self.ff(x))
    bridge=Bridge();ck=torch.load(bridge_path,weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.eval().requires_grad_(False).to(device)
    assert sum(v.numel() for v in bridge.parameters())==3285888
    mapper=ByteLevelTokens(json.loads(tok_path.read_text()));charids={c:i for i,c in enumerate(m["chars"])}
    smoke=choose(rows)
    cfg=dict(source_manifest_sha=mh,feature_manifest_sha=fmh,bridge_sha=pr["bridge_sha"],model_sha=MODEL,beta=.3,width=4,k=16,steps=96,mix=.35,smoothing=5,cap=3.,smoke=smoke)
    conf=a.run/"config.json";encoded=json.dumps(cfg,sort_keys=True)
    if conf.exists():assert conf.read_text()==encoded
    else:conf.write_text(encoded)
    if a.full:
        verified=json.loads((a.run/"pilot-verified-summary.json").read_text());assert verified["state"]=="verified" and verified["qualified"]
    out=a.run/"results";out.mkdir(exist_ok=True)
    def decode(f,lp,row,mix):
        z=q.proj(bridge(f,lp,mix));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();t=time.monotonic()
        b,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(a.run)))
        torch.mps.synchronize();pred=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else "")
        if b and not b.pending:assert pred==normalize(b.text)
        return dict(beta=.3,pred=pred,tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-t)
    with torch.inference_mode():
        for r in rows:
            if not a.full and r["index"] not in smoke:continue
            guard(a.run);k=r["index"];rec=fr[k];stem=f"{k:04d}";rp=source/"qwen-recrop-results"/(stem+".json");baseline=json.loads(rp.read_text());assert baseline["feature_sha"]==rec["feature_sha"] and baseline["n"]==len(r["ref"]) and baseline["ref_sha"]==hashlib.sha256(r["ref"].encode()).hexdigest()
            dst=out/(stem+".json")
            if dst.exists():
                o=json.loads(dst.read_text());assert o["config"]==cfg and o["baseline_sha"]==sha(rp) and o["feature_sha"]==rec["feature_sha"];continue
            fp=source/"recrop-features"/(stem+".pt");assert sha(fp)==rec["feature_sha"];f=torch.load(fp,map_location="cpu",weights_only=True)["f"]
            lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float();assert torch.isfinite(lp).all()
            x=f.float().to(device)
            # All pilot original predictions must exactly reproduce Exp39; full
            # stage reuses historical baseline after the fixed smoke is proven.
            control=None
            if k in smoke:
                control=decode(x,lp,r,0.);assert not differences(control,baseline["output"]),(k,differences(control,baseline["output"]))
            adaptive=decode(x,lp,r,cfg["mix"])
            res=dict(index=k,id=r["id"],condition=r["condition"],tag=r["tag"],ref_n=len(r["ref"]),baseline_sha=sha(rp),feature_sha=rec["feature_sha"],config=cfg,control=control,adaptive=adaptive)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(res,ensure_ascii=False));tmp.replace(dst)
            print("WARP",len(list(out.glob("*.json"))),k,baseline["output"]["edits"],adaptive["edits"],adaptive["finished"],flush=True);torch.mps.empty_cache()
    assert len(list(out.glob("*.json")))==(647 if a.full else 49);print("COMPLETE",flush=True)
if __name__=="__main__":main()
