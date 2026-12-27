"""Exp40 small matched residual adapter, only lower-face motion input differs.
The 4 component-dev speakers are held out of this adapter, not guaranteed held
out of historical pretraining. No official validation or locked-set training.
"""
from training.storage import save_checkpoint
import argparse,csv,hashlib,json,os,pathlib,random,sys,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.evaluation.ctc_prefix_experiment import sha
from training.experiments.projector_copy_teacher import MODEL

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["base","A","B"],required=True);p.add_argument("--phase",choices=["smoke","train","eval"],required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(a.run,True)
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();dev=torch.device("mps")
    run=a.run;mf=run/"manifest.json";mh=sha(mf);m=json.loads(mf.read_text());ix=run/"feature-index.json";ih=sha(ix);index=json.loads(ix.read_text());assert index["manifest_sha"]==mh and len(index["records"])==133
    rec=index["records"];assert [x["index"] for x in rec]==list(range(133)) and [x["row"] for x in rec]==m["rows"]
    verified=json.loads((run/"cache-verified.json").read_text());assert verified["state"]=="verified" and verified["feature_index_sha"]==ih
    fit=[x for x in rec if x["row"]["split"]=="fit"];val=[x for x in rec if x["row"]["split"]=="dev"];assert len(fit)==102 and len(val)==31
    assert not {x["row"]["speaker"] for x in fit}&{x["row"]["speaker"] for x in val}
    root=a.data/"qwen-asr-vision";mfref=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(mfref)==m["historical_manifest"];ref=json.loads(mfref.read_text());pr=ref["provenance"];chars=ref["chars"];charids={c:i for i,c in enumerate(chars)}
    meta=a.data/"meta_train.csv";assert sha(meta)==m["meta_sha"]
    ids={x["row"]["id"] for x in rec}
    with meta.open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in ids}
    assert ids==set(texts)
    qdir=root/"balanced-scale-8192-20261223";assert sha(qdir/"control_final.pt")==pr["bridge_sha"] and sha(root/"model/model.safetensors")==MODEL and sha(root/"model/tokenizer.json")==pr["qwen_tokenizer_sha"]
    sys.path.insert(0,str(qdir));import qwen_head as q
    assert all(not x.requires_grad for x in q.model.parameters())
    native=a.data/"cnvsrc2025-multi.pth";assert sha(native)==pr["native_checkpoint_sha"]
    state=torch.load(native,map_location="cpu",weights_only=True,mmap=True);weight=state["ctc.ctc_lo.weight"].clone().float().to(dev);bias=state["ctc.ctc_lo.bias"].clone().float().to(dev);del state
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,x):
            n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
    class Residual(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(832,128);self.conv=nn.Conv1d(128,128,3,padding=1);self.out=nn.Linear(128,768);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        def forward(self,f,motion):
            side=torch.cat((motion[...,:32]*10.,motion[...,32:]*50.),-1).tanh() if a.arm=="B" else torch.zeros_like(motion)
            x=F.gelu(self.inp(torch.cat((self.norm(f),side),-1)))
            x=x+F.gelu(self.conv(x.transpose(1,2)).transpose(1,2))
            return f+self.out(x)
    def module_hash(mod):
        h=hashlib.sha256()
        for k,t in mod.state_dict().items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    bridge=Bridge();ck=torch.load(qdir/"control_final.pt",weights_only=True,map_location="cpu");assert ck["n"]==8704 and ck["name"]=="control";bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.eval().requires_grad_(False).to(dev)
    torch.manual_seed(402026);adapter=Residual().to(dev);init_sha=module_hash(adapter);projsha=module_hash(q.proj);bridgesha=module_hash(bridge)
    cfg=dict(arm=a.arm,manifest_sha=mh,feature_index_sha=ih,initial_sha=init_sha,bridge_sha=pr["bridge_sha"],projector_sha=projsha,seed=402026,order_seed=402027,epochs=2,steps=204,lr=2e-5,weight_decay=.01,clip=1.,ce=1.,ctc=.1,static_ce=.5)
    def load(r):
        path=run/"features"/f'{r["index"]:03d}.pt';assert sha(path)==r["sha"]
        o=torch.load(path,map_location="cpu",weights_only=True);assert o["manifest_sha"]==mh and o["row"]==r["row"]
        row=r["row"];text="" if row["condition"]=="still" else texts[row["id"]]
        assert len(text)==row["chars"] and hashlib.sha256(text.encode()).hexdigest()==row["ref_sha"]
        return o["f"].to(dev),o["motion"].to(dev),text
    def loss(r):
        f,mo,text=load(r);z=adapter(f,mo);lp=F.linear(z,weight,bias)[0].float().log_softmax(-1)
        y=q.tok.encode(text,add_special_tokens=False)+[q.eot];target=torch.tensor(y,device=dev)
        x=torch.cat((q.pre,q.proj(bridge(z)),q.suf,q.embed(y[:-1])),dim=1);logits=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=len(y)).logits[0].float()
        assert logits.shape[0]==len(y);w=torch.ones_like(target,dtype=torch.float32);w[-1]=2
        ce=(F.cross_entropy(logits,target,reduction="none")*w).sum()/w.sum()
        if not text:return .5*ce-.1*lp[:,0].mean(),ce,-lp[:,0].mean()
        label=[charids.get(c,charids["<unk>"]) for c in text];assert len(label)+sum(x==y for x,y in zip(label,label[1:]))<=lp.shape[0]
        ctc=F.ctc_loss(lp[:,None,:].cpu(),torch.tensor(label),torch.tensor([lp.shape[0]]),torch.tensor([len(label)]),blank=0,zero_infinity=False).to(dev)
        return ce+.1*ctc,ce,ctc
    with torch.no_grad():
        f,mo,_=load(fit[0]);assert torch.equal(adapter(f,mo),f)
    def save(o,p):
        save_checkpoint(o,p)
    path=run/f"{a.arm}-final.pt";latest=run/f"{a.arm}-latest.pt"
    if a.phase=="eval":
        if a.arm!="base":
            d=torch.load(path,map_location="cpu",weights_only=True);assert d["config"]==cfg and d["n"]==204;adapter.load_state_dict(d["adapter"],strict=True);del d
        adapter.eval().requires_grad_(False);out=run/f"{a.arm}-eval";out.mkdir(exist_ok=True);mapper=ByteLevelTokens(json.loads((root/"model/tokenizer.json").read_text()))
        with torch.inference_mode():
            for r in val:
                guard(run);dst=out/f'{r["index"]:03d}.json';f,mo,text=load(r)
                if dst.exists():
                    d=json.loads(dst.read_text());assert d["config"]==cfg and d["index"]==r["index"] and d["ref_sha"]==r["row"]["ref_sha"];continue
                t=time.monotonic();z=adapter(f,mo);lp=F.linear(z,weight,bias)[0].cpu().double().log_softmax(-1).float()
                ii=lp.argmax(-1).unique_consecutive().tolist();pred_ctc=normalize("".join(chars[i] for i in ii if 0<i<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
                context=torch.cat((q.pre,q.proj(bridge(z)),q.suf),dim=1)
                b,stats=search(None,mapper,IncrementalPrefixScorer(lp.tolist()),charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(run)))
                pred=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else "")
                if b and not b.pending:assert pred==normalize(b.text)
                row=dict(index=r["index"],id=r["row"]["id"],speaker=r["row"]["speaker"],condition=r["row"]["condition"],ref_sha=r["row"]["ref_sha"],n=len(text),pred=pred,edits=edit_distance(text,pred),ctc_pred=pred_ctc,ctc_edits=edit_distance(text,pred_ctc),finished=bool(b and b.finished),tokens=list(b.tokens) if b else [],seconds=time.monotonic()-t,config=cfg)
                tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row,ensure_ascii=False));tmp.replace(dst);print("DEV",a.arm,r["index"],row["edits"],len(text),flush=True);torch.mps.empty_cache()
        print("EVAL COMPLETE",a.arm,flush=True);return
    assert a.arm in ("A","B")
    adapter.train();opt=torch.optim.AdamW(adapter.parameters(),lr=cfg["lr"],weight_decay=.01,foreach=False)
    order=[]
    for epoch in range(2):
        group=fit.copy();random.Random(cfg["order_seed"]+epoch).shuffle(group);order.extend(group)
    if a.phase=="smoke":order=[next(x for x in fit if x["row"]["condition"]=="real"),next(x for x in fit if x["row"]["condition"]=="still")]
    start=0
    if a.phase=="train" and path.exists():
        d=torch.load(path,map_location="cpu",weights_only=True);assert d["config"]==cfg and d["n"]==204;return
    if a.phase=="train" and latest.exists():
        d=torch.load(latest,map_location="cpu",weights_only=True);assert d["config"]==cfg;adapter.load_state_dict(d["adapter"],strict=True);opt.load_state_dict(d["opt"]);start=d["n"];del d
    for j,r in enumerate(order[start:],start):
        guard(run);torch.manual_seed(402100+j);opt.zero_grad(set_to_none=True);before=module_hash(adapter) if a.phase=="smoke" else None
        l,ce,ctc=loss(r);assert torch.isfinite(l);l.backward();assert all(v.grad is None for v in q.model.parameters()) and all(v.grad is None for v in bridge.parameters())
        g=nn.utils.clip_grad_norm_(adapter.parameters(),1.);assert torch.isfinite(g) and float(g)>0;opt.step()
        if before:assert module_hash(adapter)!=before and module_hash(q.proj)==projsha and module_hash(bridge)==bridgesha
        if (j+1)%8==0 or before:print("TRAIN",a.arm,j+1,len(order),float(l.detach()),float(ce.detach()),float(ctc.detach()),float(g),flush=True);torch.mps.empty_cache()
        if a.phase=="train" and ((j+1)%16==0 or j+1==len(order)):save(dict(config=cfg,n=j+1,adapter={k:v.detach().cpu() for k,v in adapter.state_dict().items()},opt=opt.state_dict()),latest)
    assert module_hash(q.proj)==projsha and module_hash(bridge)==bridgesha and module_hash(adapter)!=init_sha
    if a.phase=="train":save(dict(config=cfg,n=204,adapter={k:v.detach().cpu() for k,v in adapter.state_dict().items()}),path)
    print("SMOKE PASS" if a.phase=="smoke" else "TRAIN COMPLETE",a.arm,flush=True)
if __name__=="__main__":main()
