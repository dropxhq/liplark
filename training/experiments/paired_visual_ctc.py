"""Local P1: matched native CTC adaptation followed by a frozen-Qwen bridge. No network."""
from training.storage import save_checkpoint
import argparse, collections, contextlib, hashlib, importlib.util, json, os, random, re
import shutil, subprocess, sys, tempfile, time, unicodedata, zipfile
from pathlib import Path

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--phase',choices=['prepare','smoke','train','cache','eval'],required=True)
    p.add_argument('--arm',choices=['head','last2'],default='head')
    p.add_argument('--stage',type=int,choices=[1,2],default=1)
    return p.parse_args()
def clean(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s) if not (c.isspace() or unicodedata.category(c).startswith('P')))
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        now=[i]
        for j,d in enumerate(b,1): now.append(min(now[-1]+1,prev[j]+1,prev[j-1]+(c!=d)))
        prev=now
    return prev[-1]
def resource_snapshot(d):
    def get(*a): return subprocess.check_output(a,text=True,timeout=10)
    n,u=re.search(r'used = ([\d.]+)([MG])',get('/usr/sbin/sysctl','vm.swapusage')).groups()
    swap=float(n)*(1024 if u=='G' else 1)
    vm=get('/usr/bin/vm_stat')
    page_size=int(re.search(r'page size of (\d+) bytes',vm).group(1))
    out=int(re.search(r'^Swapouts:\s+(\d+)\.',vm,re.M).group(1))*page_size/2**20
    free=int(re.search(r'free percentage: (\d+)%',get('/usr/bin/memory_pressure','-Q')).group(1))
    ac='AC Power' in get('/usr/bin/pmset','-g','batt'); therm=get('/usr/bin/pmset','-g','therm')
    return dict(free_pct=free,swap_mib=swap,swapout_mib=out,disk_gib=shutil.disk_usage(d).free/2**30,ac=ac,thermal_ok='No thermal warning' in therm and 'No performance warning' in therm)
def evaluate_guard(r,baseline=None):
    ok=r['ac'] and r['free_pct']>=25 and r['disk_gib']>20 and r['thermal_ok']
    if baseline is None:
        ok=ok and r['swap_mib']<=256
    else:
        initial,initial_out=baseline
        growth=r['swapout_mib']-initial_out
        ok=ok and 0<=initial<=3072 and 0<=growth<=1024 and r['swap_mib']<=min(4096,initial+1024)
        r=dict(r,new_swapout_mib=growth,swap_baseline_mib=initial)
    if not ok:raise RuntimeError(f'Resource guard: {r}')
    return r
def guard(d):
    raw=os.environ.get('LIPLARK_P1_SWAP_BASELINE')
    baseline=tuple(json.loads(raw)) if raw else None
    return evaluate_guard(resource_snapshot(d),baseline)
def cache_file(root,r,teacher=False):
    i=r['index']
    owner='balanced-scale-2048-20261223' if i>=1191 else 'warm2a-logit-kd-20261223'
    sub='teacher' if teacher else ('features' if i>=1191 else 'enhanced_features')
    return root/owner/sub/f'{i:04d}.pt'
def get_rows(root):
    rows=json.loads((root/'late-vision-kd-20261223/manifest.json').read_text())
    rows += [json.loads(line) for line in (root/'balanced-scale-2048-20261223/new_train.jsonl').read_text().splitlines()]
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']
    assert len(set(r['index'] for r in rows))==len(rows)
    assert collections.Counter(r['condition'] for r in train)==dict(real=2048,still=32)
    assert collections.Counter(r['condition'] for r in val)==dict(real=495,still=64,shuffled=88)
    assert len(set(r['id'] for r in train if r['condition']=='real'))==2048
    assert not {r['id'].split('_')[0] for r in train}&{r['id'].split('_')[0] for r in val}
    return train,val
def prepare(root,run):
    train,val=get_rows(root)
    for r in train+val:
        assert cache_file(root,r).is_file(),r
        if r['split']=='train' and r['condition']=='real': assert cache_file(root,r,True).is_file(),r
    s=json.dumps(train+val,ensure_ascii=False,sort_keys=True,separators=(',',':'))
    path=run/'manifest.json'
    if path.exists(): assert path.read_text()==s
    else:path.write_text(s)
    print(json.dumps(dict(train_real=2048,train_static=32,eval=647,speakers=len({r['id'].split('_')[0] for r in train if r['condition']=='real'}),sha256=hashlib.sha256(s.encode()).hexdigest(),guard=guard(run))))
def main(args):
    os.umask(0o077);base=args.data.resolve();root=base/'qwen-asr-vision';run=args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    if args.phase=='prepare': return prepare(root,run)
    print('GUARD',guard(run),flush=True)
    if os.getpriority(os.PRIO_PROCESS,0)<15 or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':
        raise RuntimeError('Launch with nice >=15 and PYTORCH_ENABLE_MPS_FALLBACK=0.')
    train,val=get_rows(root);text=(run/'manifest.json').read_text();assert json.loads(text)==train+val
    mh=hashlib.sha256(text.encode()).hexdigest()
    import torch,cv2,numpy as np,yaml
    from torch import nn
    from torch.nn import functional as F
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.backends.mps.is_available()
    device=torch.device('mps');torch.manual_seed(4119)
    source=base/'cnvsrc2025-source/VSR'
    sys.path.insert(0,str(source));sys.path.append(str(base/'qwen25vl-verify/.venv/lib/python3.11/site-packages'))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=['<blank>',*dict.fromkeys(s.split()[0] for s in (source/'datamodule/char_units.txt').read_text().splitlines() if s.strip()),'<eos>']
    charid={s:i for i,s in enumerate(chars)}
    def read(p): return torch.load(p,map_location='cpu',weights_only=True)
    def save(x,p):
        save_checkpoint(x,p)
    def snapshot(module):
        return {k:v.detach().cpu() for k,v in module.state_dict().items()}
    # Never co-reside the audio/LM and visual models on the 36-GB machine.
    if args.stage==1 or args.phase=='cache':
        model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((source/'conf/test_cnvsrc-multi.yaml').read_text())['model']['visual_backbone']))
        model.load_state_dict(read(base/'cnvsrc2025-multi.pth'),strict=True)
        encoder=model.encoder;head=model.ctc.ctc_lo;del model
        encoder.eval().requires_grad_(False);head.eval().requires_grad_(False)
        blocks=nn.ModuleList(list(encoder.encoders)[-2:])
        visual=read(root/'ctc-scale-attn-20261223/new_final.pt')
        assert visual['n']==1088
        param=dict(encoder.named_parameters())
        want={k for k,v in param.items() if id(v) in {id(x) for x in blocks.parameters()}}
        assert set(visual['vision'])==want
        with torch.no_grad():
            for k,v in visual['vision'].items():param[k].copy_(v)
        del param,visual
        encoder.to(device);head.to(device)
    frozen2=args.arm=='head';stage=args.stage
    label=f'{args.arm}-s{stage}'
    final=run/f'{label}-final.pt';latest=run/f'{label}-latest.pt'
    if args.phase=='train' and final.exists():
        d=read(final);assert d['hash']==mh and d['n']==len(train) and d['label']==label
        print('ALREADY TRAINED',label);return
    if args.phase=='eval':assert stage==2
    s1sha=None
    if stage==2 and args.phase!='smoke':
        with (run/f'{args.arm}-s1-final.pt').open('rb') as fp:s1sha=hashlib.file_digest(fp,'sha256').hexdigest()
    need_q=stage==2 and args.phase!='cache'
    def read_stage1():
        d=read(run/f'{args.arm}-s1-final.pt');assert d['n']==len(train) and d['hash']==mh and d['label']==f'{args.arm}-s1'
        head.load_state_dict(d['head'],strict=True)
        if not frozen2:blocks.load_state_dict(d['blocks'],strict=True)
    if args.phase=='cache':read_stage1()
    if stage==1:
        head.requires_grad_(True)
        if not frozen2:blocks.requires_grad_(True)
        assert sum(x.numel() for x in encoder.parameters() if x.requires_grad)==(0 if frozen2 else 28408320)
    if need_q:
        # Reuse exact Qwen projector / token framing / greedy decoder of the historical baseline.
        spec=importlib.util.spec_from_file_location('p1_qwen',root/'late-vision-kd-20261223/qwen_head.py')
        q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
        assert not any(x.requires_grad for x in q.model.parameters())
        class Bridge(nn.Module):
            def __init__(self):
                super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
            def forward(self,x):
                n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
                x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode='linear',align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
                i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
                x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0]
                return self.out(x+self.ff(x))
        bridge=Bridge();ck=read(root/'balanced-scale-8192-20261223/control_final.pt');assert ck['n']==8704 and ck['name']=='control'
        bridge.load_state_dict(ck['bridge'],strict=True);del ck;bridge.to(device)
    def state():
        if stage==2:return {'bridge':snapshot(bridge),'s1sha':s1sha}
        return dict(head=snapshot(head),**({} if frozen2 else {'blocks':snapshot(blocks)}))
    def load_state(d):
        assert d['hash']==mh and d['label']==label
        if stage==2:
            assert d['s1sha']==s1sha
            bridge.load_state_dict(d['bridge'],strict=True)
        else:
            head.load_state_dict(d['head'],strict=True)
            if not frozen2:blocks.load_state_dict(d['blocks'],strict=True)
    def cache(r):
        d=read(cache_file(root,r));assert d['index']==r['index'] and d['f'].shape==(1,d['frames'],768)
        return d['f'].float().to(device)
    def feature(r,z,path):
        id=r['id'].removesuffix('-still')
        if r['split']=='val' and id in ('still_01','still_02','still_03'):path.write_bytes((base/'qwen25vl-verify/clips'/f'{id}.mp4').read_bytes())
        else:path.write_bytes(z.read(f"processed_{r['split']}/{id}.mp4"))
        c=cv2.VideoCapture(str(path));frames=[]
        try:
            assert 24.5<=c.get(cv2.CAP_PROP_FPS)<=25.5
            while True:
                ok,f=c.read()
                if not ok:break
                g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);h,w=g.shape;assert min(h,w)>=88;y,x=(h-88)//2,(w-88)//2;frames.append(g[y:y+88,x:x+88])
        finally:c.release()
        assert 20<=len(frames)<=600
        if r['condition']=='still':frames=[frames[0]]*75
        elif r['condition']=='shuffled':frames=[frames[i] for i in np.random.default_rng(20261222).permutation(len(frames))]
        v=torch.from_numpy(np.stack(frames)).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
        f,_=encoder(v,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all()
        return f
    cachedir=run/(args.arm+'-f32')
    def ctc_text(f):
        idx=head(f)[0].argmax(-1).unique_consecutive().tolist()
        return clean(''.join(chars[k] for k in idx if 0<k<len(chars)-1).replace('<unk>','□').replace('<space>',' ').replace('▁',' '))
    def final_cache(r):
        d=read(cachedir/f"{r['index']:04d}.pt")
        assert d['id']==r['id'] and d['index']==r['index'] and d['hash']==mh and d['arm']==args.arm
        assert (d['s1sha'],d['split'],d['tag'],d['condition'])==(s1sha,r['split'],r['tag'],r['condition'])
        assert d['f'].dtype==torch.float32 and d['f'].ndim==3 and d['f'].shape[0]==1 and d['f'].shape[2]==768
        return d
    if args.phase=='cache':
        assert stage==2
        cachedir.mkdir(exist_ok=True)
        for split,items in [('train',train),('val',val)]:
            with tempfile.TemporaryDirectory(dir=run) as td,zipfile.ZipFile(base/f'processed_{split}.zip') as z,torch.inference_mode():
                for j,r in enumerate(items):
                    if j%16==0:guard(run)
                    path=cachedir/f"{r['index']:04d}.pt"
                    if path.exists():final_cache(r);continue
                    t=time.monotonic();f=feature(r,z,Path(td)/'v.mp4');torch.mps.synchronize();es=time.monotonic()-t
                    save(dict(arm=args.arm,id=r['id'],index=r['index'],hash=mh,s1sha=s1sha,split=r['split'],tag=r['tag'],condition=r['condition'],f=f.detach().cpu().float(),ctc=ctc_text(f) if split=='val' else None,encoder_sec=es),path)
                    if j%32==0:print('CACHE',split,j+1,flush=True);torch.mps.empty_cache()
        print('CACHE COMPLETE',args.arm,flush=True);return
    def ctc(f,r):
        t=[charid.get(c,charid['<unk>']) for c in clean(r['ref'])]
        lp=head(f).float().log_softmax(-1)
        if not t:return -.5*lp[0,:,0].mean()
        assert lp.shape[1]>=len(t)+sum(a==b for a,b in zip(t,t[1:])),r['id']
        return F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(t),torch.tensor([lp.shape[1]]),torch.tensor([len(t)]),blank=0,zero_infinity=False).to(device)
    def kd(f,r):
        ids=q.tok.encode(clean(r['ref']),add_special_tokens=False)+[q.eot]
        x=torch.cat((q.pre,q.proj(bridge(f)),q.suf,q.embed(ids[:-1])),dim=1)
        y=torch.tensor(ids,device=device)
        l=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
        assert l.shape[0]==len(ids)
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        def avg(a):return (a*w).sum()/w.sum()
        ce=avg(F.cross_entropy(l,y,reduction='none'))
        if r['condition']=='still':return .5*ce
        d=read(cache_file(root,r,True));assert d['id']==r['id'] and torch.equal(y.cpu(),d['ids'])
        top=F.log_softmax(l/2,dim=-1).gather(-1,d['top'].to(device))
        tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log()
        probs=d['p'].to(device)
        return ce+.3*4*avg((probs*(probs.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1))
    order=train.copy();random.Random(7370+stage).shuffle(order)
    def checkpoint(i):return dict(label=label,hash=mh,n=i,**state())
    if args.phase!='eval':
        groups=[dict(params=list(bridge.parameters()),lr=2e-5)] if stage==2 else [dict(params=list(head.parameters()),lr=2e-5)]+([] if frozen2 else [dict(params=list(blocks.parameters()),lr=5e-6)])
        pts=[x for g in groups for x in g['params']];opt=torch.optim.AdamW(groups,weight_decay=.01,foreach=False)
        start=0
        if latest.exists() and args.phase=='train':
            d=read(latest);load_state(d);opt.load_state_dict(d['opt']);start=d['n'];del d
        smoke=args.phase=='smoke';n=len(order) if not smoke else 1
        if smoke:order=[next(r for r in train if r['condition']=='real')]
        with tempfile.TemporaryDirectory(dir=run) as td,zipfile.ZipFile(base/'processed_train.zip') as z:
            for i in range(start,n):
                if i%16==0:print('GUARD',guard(run),flush=True)
                r=order[i];torch.manual_seed(81920+stage*10000+i);opt.zero_grad(set_to_none=True)
                if stage==1:
                    with torch.set_grad_enabled(not frozen2):f=feature(r,z,Path(td)/'v.mp4')
                else:f=cache(r) if smoke else final_cache(r)['f'].to(device)
                if smoke and stage==1:
                    d=f.detach()-cache(r);assert float(d.square().mean().sqrt())<.001 and float(d.abs().max())<.02
                loss=ctc(f,r) if stage==1 else kd(f,r);assert torch.isfinite(loss)
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(pts,1.);assert torch.isfinite(grad) and float(grad)>0
                if smoke:
                    checks=[]
                    for g in groups:
                        p=next(p for p in g['params'] if p.grad is not None and float(p.grad.norm())>0)
                        checks.append((p,p.detach().clone()))
                    if stage==1:assert all(p.grad is None for p in encoder.parameters() if not p.requires_grad)
                    if stage==2:assert all(p.grad is None for p in q.model.parameters())
                opt.step()
                if smoke:assert all(not torch.equal(a,b) for a,b in checks)
                if (i+1)%16==0 or smoke:print(json.dumps(dict(label=label,n=i+1,total=n,id=r['id'],loss=float(loss.detach()),grad=float(grad))),flush=True);torch.mps.empty_cache()
                if not smoke and ((i+1)%32==0 or i+1==n):
                    save(dict(**checkpoint(i+1),opt=opt.state_dict()),latest)
        if not smoke:save(checkpoint(n),final)
        print('SMOKE PASS' if smoke else 'TRAIN COMPLETE',label,n,guard(run),flush=True);return
    d=read(final);load_state(d);assert d['n']==len(order);del d
    bridge.eval().requires_grad_(False)
    path=run/f'{args.arm}-eval.jsonl'; existing=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    keys=('index','id','tag','condition');assert len(existing)<=len(val)
    for a,b in zip(existing,val):assert all(a[k]==b[k] for k in keys) and a['hash']==mh
    with tempfile.TemporaryDirectory(dir=run) as td,zipfile.ZipFile(base/'processed_val.zip') as z,torch.inference_mode():
        for j,r in enumerate(val):
            if j<len(existing):continue
            if j%16==0:guard(run)
            c=final_cache(r);f=c['f'].to(device);es=c['encoder_sec'];pt=c['ctc'];assert isinstance(pt,str)
            t=time.monotonic();pred,trunc=q.decode(q.proj(bridge(f)));torch.mps.synchronize();ds=time.monotonic()-t
            pred=clean(pred);ref=clean(r['ref'])
            row={k:r[k] for k in keys};row.update(hash=mh,n=len(ref),edits=distance(ref,pred),ctc_edits=distance(ref,pt),pred=pred,ctc_pred=pt,truncated=trunc,encoder_sec=es,decoder_sec=ds)
            with path.open('a') as o:o.write(json.dumps(row,ensure_ascii=False)+'\n')
            if j%16==0: print('EVAL',args.arm,j+1,flush=True);torch.mps.empty_cache()
    assert sum(1 for _ in path.open())==647
    print('EVAL COMPLETE',args.arm,flush=True)
if __name__=='__main__':main(cli())
