"""Experiment31 A/C: same official start, one speaker-adversarial variable.
Train fit only; evaluate dev only. CTC is a diagnostic, not final output.
"""
from training.storage import save_checkpoint
import argparse,collections,csv,hashlib,json,os,pathlib,random,sys,tempfile,time,zipfile
from training.evaluation.cer import normalize,edit_distance
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
MANIFEST="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def guard(run):return evaluate_guard(resource_snapshot(run),None)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--arm",choices=["A","C"],required=True);p.add_argument("--phase",choices=["smoke","train","dev"],required=True);a=p.parse_args()
    os.umask(0o077); assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    guard(a.run);mfile=a.run/"manifest.json";assert sha(mfile)==MANIFEST;m=json.loads(mfile.read_text())
    assert sha(a.data/"meta_train.csv")==m["metadata_sha"]["meta_train.csv"]
    fit=m["sets"]["fit_real"];still=m["sets"]["fit_still_source"];dev=m["sets"]["dev_real"];devstill=m["sets"]["dev_still_source"]
    assert [len(x) for x in (fit,still,dev,devstill)]==[2048,32,300,32]
    people=sorted(m["split_speakers"]["fit"]);assert len(people)==145
    assert all(x["speaker"] in people for x in fit+still) and all(x["speaker"] not in people for x in dev+devstill)
    def items(real,static):return [dict(x,condition="real") for x in real]+[dict(x,condition="still") for x in static]
    train=items(fit,still);val=items(dev,devstill)
    wanted={x["id"]:x for x in (train if a.phase!="dev" else val)}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for i,t in texts.items(): assert hashlib.sha256(t.encode()).hexdigest()==wanted[i]["text_sha"]
    import torch, cv2, numpy as np, yaml
    from torch import nn
    from torch.nn import functional as F
    from training.experiments.speaker_invariant_losses import SpeakerAdversary
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1);assert torch.backends.mps.is_available()
    torch.manual_seed(4119);device=torch.device("mps")
    src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (src/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]; charid={c:i for i,c in enumerate(chars)}
    ckpt=a.data/"cnvsrc2025-multi.pth";source_sha=sha(ckpt)
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"),strict=True)
    encoder=model.encoder;head=model.ctc.ctc_lo;del model
    encoder.eval().requires_grad_(False);head.eval().requires_grad_(True);blocks=nn.ModuleList(list(encoder.encoders)[-2:]);blocks.requires_grad_(True)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad)==28408320
    encoder.to(device);head.to(device)
    # Do not enable dropout in frozen or adapted backbone: same deterministic historical treatment.
    adv=SpeakerAdversary().to(device) if a.arm=="C" else None
    speakerid={s:i for i,s in enumerate(people)}
    groups=[dict(params=list(head.parameters()),lr=2e-5),dict(params=list(blocks.parameters()),lr=5e-6)]
    if adv is not None:groups.append(dict(params=list(adv.parameters()),lr=2e-5))
    params=[q for g in groups for q in g["params"]];optimizer=torch.optim.AdamW(groups,weight_decay=.01,foreach=False)
    config=dict(manifest=MANIFEST,source_sha=source_sha,arm=a.arm,steps=2080,seed=7371,head_lr=2e-5,vision_lr=5e-6,adv_lr=2e-5,adv_schedule=[.01,.1,208],static_loss=.5,clip=1.,weight_decay=.01)
    def state(n):
        snap=lambda x:{k:v.detach().cpu() for k,v in x.state_dict().items()}
        return dict(config=config,n=n,head=snap(head),blocks=snap(blocks),adv=snap(adv) if adv is not None else None)
    def restore(s):
        assert s["config"]==config
        head.load_state_dict(s["head"]);blocks.load_state_dict(s["blocks"])
        if adv is not None:adv.load_state_dict(s["adv"])
    def save(obj,path):
        save_checkpoint(obj,path)
    def feature(r,z,path):
        path.write_bytes(z.read(f"processed_train/{r['id']}.mp4"));cap=cv2.VideoCapture(str(path));frames=[]
        try:
            assert 24.5<=cap.get(cv2.CAP_PROP_FPS)<=25.5
            while True:
                ok,bgr=cap.read()
                if not ok:break
                g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);assert g.shape==(96,96);frames.append(g[4:92,4:92])
        finally:cap.release()
        assert len(frames)>0
        if r["condition"]=="still":frames=[frames[0]]*75
        x=torch.from_numpy(np.stack(frames)).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
        f,_=encoder(x,None);assert f.shape==(1,len(frames),768) and torch.isfinite(f).all()
        return f
    def ctc_loss(f,r):
        ref=texts[r["id"]] if r["condition"]=="real" else "";t=[charid.get(c,charid["<unk>"]) for c in ref]
        lp=head(f).float().log_softmax(-1)
        if not t:return -.5*lp[0,:,0].mean()
        assert lp.shape[1]>=len(t)+sum(x==y for x,y in zip(t,t[1:])),r["id"]
        # Deliberate CPU CTC operator from the existing MPS implementation, not fallback.
        return F.ctc_loss(lp.transpose(0,1).cpu(),torch.tensor(t),torch.tensor([lp.shape[1]]),torch.tensor([len(t)]),blank=0,zero_infinity=False).to(device)
    out=a.run/f"{a.arm}-visual-final.pt";latest=a.run/f"{a.arm}-visual-latest.pt"
    if a.phase=="dev":
        s=torch.load(out,map_location="cpu",weights_only=True);restore(s);assert s["n"]==2080;del s
        results=a.run/f"{a.arm}-ctc-dev";results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.run) as tmp,zipfile.ZipFile(a.data/"processed_train.zip") as z,torch.inference_mode():
            for j,r in enumerate(val):
                guard(a.run)
                fn=results/(r["id"]+".json")
                if fn.exists():assert json.loads(fn.read_text())["config"]==config;continue
                ref=texts[r["id"]] if r["condition"]=="real" else "";f=feature(r,z,pathlib.Path(tmp)/"v.mp4");idx=head(f)[0].argmax(-1).unique_consecutive().tolist()
                pred=normalize("".join(chars[k] for k in idx if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
                v=dict(id=r["id"],condition=r["condition"],speaker=r["speaker"],ref_chars=len(ref),edits=edit_distance(ref,pred),nonempty=bool(pred),config=config)
                tmpf=fn.with_suffix(".tmp");tmpf.write_text(json.dumps(v));tmpf.replace(fn)
                if (j+1)%16==0:print("DEV",a.arm,j+1,flush=True);torch.mps.empty_cache()
        return
    order=train.copy();random.Random(config["seed"]).shuffle(order)
    smoke=a.phase=="smoke"
    if smoke:order=[fit[0]|{"condition":"real"},still[0]|{"condition":"still"}]
    start=0
    if not smoke and out.exists():
        s=torch.load(out,map_location="cpu",weights_only=True);assert s["config"]==config and s["n"]==2080;return
    if not smoke and latest.exists():
        s=torch.load(latest,map_location="cpu",weights_only=True);restore(s);optimizer.load_state_dict(s["opt"]);start=s["n"];del s
    with tempfile.TemporaryDirectory(dir=a.run) as tmp,zipfile.ZipFile(a.data/"processed_train.zip") as z:
        for j in range(start,len(order)):
            r=order[j];guard(a.run);torch.manual_seed(91920+j);optimizer.zero_grad(set_to_none=True)
            f=feature(r,z,pathlib.Path(tmp)/"v.mp4");base=ctc_loss(f,r);loss=base;aux=None
            scale=.01+.09*min(j/208,1)
            if adv is not None and r["condition"]=="real":
                logits=adv(f,torch.ones(f.shape[:2],dtype=torch.bool,device=device),scale)
                aux=F.cross_entropy(logits,torch.tensor([speakerid[r["speaker"]]],device=device));loss=base+aux
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None for p in encoder.parameters() if not p.requires_grad)
            if adv is not None and r["condition"]=="still":assert all(p.grad is None for p in adv.parameters())
            grad=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(grad) and float(grad)>0
            if smoke:
                checks=[]
                for g in groups[:2]+(groups[2:] if aux is not None else []):
                    q=next(q for q in g["params"] if q.grad is not None and float(q.grad.norm())>0);checks.append((q,q.detach().clone()))
            optimizer.step()
            if smoke:assert all(not torch.equal(q,v) for q,v in checks)
            if smoke or (j+1)%16==0:
                print("TRAIN",a.arm,j+1,len(order),"ctc",float(base.detach()),"speaker",None if aux is None else float(aux.detach()),"grad",float(grad),flush=True);torch.mps.empty_cache()
            if not smoke and ((j+1)%32==0 or j+1==len(order)):save(dict(**state(j+1),opt=optimizer.state_dict()),latest)
    if smoke:print("SMOKE PASS",a.arm,guard(a.run),flush=True)
    else:save(state(len(order)),out);print("TRAIN COMPLETE",a.arm,flush=True)
if __name__=="__main__":main()
