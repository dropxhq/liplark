"""Actual Qwen/bridge padded true-batch equivalence and short throughput validation."""
import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import time
import torch
from torch.nn import functional as F
from training.evaluation.cuda_native_runtime import CudaGuard,load_qwen
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
from training.experiments.batched_visual_bridge import BatchedVisualBridge,packed_qwen_logits
from training.experiments.projector_copy_teacher import MODEL
from training.experiments.recrop_scale_ctc import write

def load(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    p.add_argument("--run",type=pathlib.Path,required=True)
    p.add_argument("--phase",choices=["smoke","bench"],required=True)
    p.add_argument("--batch",type=int,choices=[1,2,4],default=4)
    p.add_argument("--mode",choices=["true","accum"],default="true")
    a=p.parse_args()
    os.umask(0o077)
    assert os.getpriority(os.PRIO_PROCESS,0)>=15
    r=a.run
    r.mkdir(exist_ok=True,parents=True)
    guard=CudaGuard(r)
    # The target CUDA device may map to any physical GPU.
    pids=subprocess.check_output(["nvidia-smi",f"--id={guard.gpu_uuid}","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True,timeout=5).split()
    if any(pid!=str(os.getpid()) for pid in pids):
        raise RuntimeError(f"CUDA batch probe requires an idle target GPU: {guard.gpu_uuid}")
    guard(True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda:0")
    d=a.data;root=d/"qwen-asr-vision";old=r.parent/"visual-bridge-transfer-20261227"
    train=r.parent/"bridge-multiepoch-20261226/train-manifest.json"
    fitmf=old/"fit-feature-manifest.json"
    cache=load(old/"cache-verified.json")
    assert cache["state"]=="verified" and cache["fit_sha"]==sha(fitmf) and cache["train_sha"]==sha(train)
    spec=load(train)
    fresh={x["index"]:x for x in load(fitmf)["rows"]}
    real=[x for x in spec["rows"] if x["row"]["condition"]=="real"][:3072]
    still=[x for x in spec["rows"] if x["row"]["condition"]=="still"]
    assert len(real)==3072 and len(still)==24
    fit=set(load(root/"speaker-invariant-20261225/manifest.json")["split_speakers"]["fit"])
    assert all(x["row"]["split"]=="train" and x["row"]["id"].split("_")[0] in fit for x in real+still)
    warm=old/"B-final.pt"
    assert sha(warm)=="a9632db82e8bbc29103eae8f81805c68cc711fe524f45bc161c011f78f336094"
    assert sha(root/"model/model.safetensors")==MODEL
    q=load_qwen(root/"model")
    assert not any(v.requires_grad for v in q.model.parameters())
    ck=torch.load(warm,map_location="cpu",weights_only=True)
    assert ck["n"]==12672
    state=ck["bridge"]
    def model():
        b=BatchedVisualBridge()
        b.load_state_dict(state,strict=True)
        return b.to(device).eval()
    def example(item):
        row=item["row"];m=fresh[row["index"]]
        assert row["id"]==m["id"] and row["condition"]==m["condition"] and m["frames"]==item["frames"]
        fp=old/"fit-features"/f'{row["index"]:04d}.pt'
        assert sha(fp)==m["feature_sha"]
        o=torch.load(fp,map_location="cpu",weights_only=True)
        assert o["index"]==row["index"] and o["f"].shape==(1,m["frames"],768)
        f=o["f"].float().to(device)
        ids=q.tok.encode(normalize(row["ref"]),add_special_tokens=False)+[q.eot]
        y=torch.tensor(ids,device=device)
        teacher=None
        if row["condition"]=="real":
            fp=root/item["teacher"]
            assert sha(fp)==item["teacher_sha"]
            v=torch.load(fp,map_location="cpu",weights_only=True)
            assert v["index"]==row["index"] and v["id"]==row["id"] and torch.equal(y.cpu(),v["ids"])
            top=v["top"].to(device);prob=v["p"].to(device)
            assert top.shape==(len(ids),64) and prob.shape==(len(ids),65) and torch.isfinite(prob).all() and (prob>=0).all() and torch.allclose(prob.sum(-1),torch.ones(len(ids),device=device),atol=1e-4)
            teacher=(top,prob)
        return (f,ids,y,teacher)
    def loss(logits,y,teacher):
        w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
        ce=(F.cross_entropy(logits,y,reduction="none")*w).sum()/w.sum()
        if teacher is None:return .5*ce
        topids,prob=teacher
        top=F.log_softmax(logits/2,dim=-1).gather(-1,topids)
        tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log()
        per=4*(prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1)
        return ce+.3*(per*w).sum()/w.sum()
    def context(v,ids):
        return torch.cat((q.pre,q.proj(v),q.suf,q.embed(ids[:-1])),dim=1)
    def single(b,ex):
        f,ids,y,t=ex
        c=context(b(f),ids)
        l=q.model(inputs_embeds=c,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
        return l,loss(l,y,t)
    def true(b,examples):
        vs=b.forward_batch([x[0] for x in examples])
        cs=[context(v,x[1]) for v,x in zip(vs,examples)]
        logits=packed_qwen_logits(q,cs,[len(x[1]) for x in examples])
        return [(l,loss(l,x[2],x[3])) for l,x in zip(logits,examples)]
    if a.phase=="smoke":
        # Three duration-stratified real and one still (all available fit-only).
        sortedreal=sorted(real,key=lambda x:x["frames"])
        selected=[sortedreal[0],sortedreal[len(sortedreal)//2],sortedreal[-1],still[0]]
        examples=list(map(example,selected))
        b1,b2=model(),model()
        o1=torch.optim.AdamW(b1.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
        o2=torch.optim.AdamW(b2.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
        logits1=[];losses1=[]
        torch.cuda.reset_peak_memory_stats()
        for ex in examples:
            guard()
            l,v=single(b1,ex)
            assert torch.isfinite(v)
            logits1.append(l.detach().cpu())
            losses1.append(float(v.detach()))
            (v/4).backward()
        guard()
        output2=true(b2,examples)
        for l,(_,v) in zip(logits1,output2):
            assert torch.isfinite(v)
        losses2=[float(v.detach()) for _,v in output2]
        logit_error=[]
        for l,(z,_) in zip(logits1,output2):
            zz=z.detach().cpu()
            torch.testing.assert_close(l,zz,atol=8e-4,rtol=8e-4)
            logit_error.append(float((l-zz).abs().max()))
        torch.testing.assert_close(torch.tensor(losses1),torch.tensor(losses2),atol=2e-4,rtol=2e-4)
        guard()
        (sum(v for _,v in output2)/4).backward()
        guard()
        del output2
        gd=gn=0.
        for x,y in zip(b1.parameters(),b2.parameters()):
            assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()
            gd+=float((x.grad-y.grad).square().sum())
            gn+=float(x.grad.square().sum())
        relative_grad=(gd/max(gn,1e-20))**.5
        assert relative_grad<.005,relative_grad
        torch.nn.utils.clip_grad_norm_(b1.parameters(),1.)
        torch.nn.utils.clip_grad_norm_(b2.parameters(),1.)
        guard()
        o1.step();o2.step()
        ud=un=0.
        for (name,x),y in zip(b1.named_parameters(),b2.parameters()):
            s=state[name].to(device)
            ud+=float((x-y).square().sum());un+=float((x-s).square().sum())
        relative_update=(ud/max(un,1e-20))**.5
        assert relative_update<.03,relative_update
        assert all(v.grad is None for v in q.model.parameters())
        torch.cuda.synchronize();guard(force=True)
        out=dict(state="passed",thermal=guard.pacer.metrics() if guard.pacer else dict(paced=False),ids=[x["row"]["id"] for x in selected],frames=[x["frames"] for x in selected],targets=[len(x[1]) for x in examples],loss_single=losses1,loss_true=losses2,max_logit_abs=logit_error,relative_grad=relative_grad,relative_adamw_update=relative_update,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        write(r/"smoke-result.json",out)
        print(json.dumps(out,indent=2))
        return
    # Match original pilot pool, deterministic length-bucket order inside each
    # 20-example warmup and 100-example timed segment. Compare equal grouping.
    assert load(r/"smoke-result.json")["state"]=="passed"
    order=real+still*4
    random.Random(630127).shuffle(order)
    order=[x for x in order if x["row"]["condition"]=="real"][:116]+still[:4]
    order=sorted(order[:20],key=lambda x:x["frames"])+sorted(order[20:],key=lambda x:x["frames"])
    b=model();opt=torch.optim.AdamW(b.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
    warmup=20;start=None;updates=0;total_frames=total_targets=0
    for off in range(0,len(order),a.batch):
        if off==warmup:
            torch.cuda.synchronize();start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        guard()
        examples=list(map(example,order[off:off+a.batch]))
        opt.zero_grad(set_to_none=True)
        if a.mode=="true":
            outs=true(b,examples)
            v=sum(x[1] for x in outs)/len(examples)
            assert torch.isfinite(v)
            v.backward();del outs,v
        else:
            for i,ex in enumerate(examples):
                # A micro-batch cooling pause leaves accumulated gradients intact.
                if i:guard()
                l,v=single(b,ex)
                assert torch.isfinite(v)
                (v/len(examples)).backward()
                del l,v
        guard()
        g=torch.nn.utils.clip_grad_norm_(b.parameters(),1.)
        assert torch.isfinite(g) and float(g)>0
        opt.step();updates+=1
        if off>=warmup:
            total_frames+=sum(x[0].shape[1] for x in examples)
            total_targets+=sum(len(x[1]) for x in examples)
        if (off+a.batch)%16==0:torch.cuda.empty_cache()
    torch.cuda.synchronize();guard(force=True);elapsed=time.monotonic()-start
    assert updates==120//a.batch and all(v.grad is None for v in q.model.parameters())
    write(r/f"{a.mode}-batch{a.batch}-result.json",dict(state="passed",mode=a.mode,batch=a.batch,timed_examples=100,timed_updates=100//a.batch,seconds=elapsed,samples_per_second=100/elapsed,frames_per_second=total_frames/elapsed,targets_per_second=total_targets/elapsed,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,thermal=guard.pacer.metrics() if guard.pacer else dict(paced=False)))
if __name__=="__main__":main()
