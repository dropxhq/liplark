"""Exp33: fixed fit/dev diagnostic of existing projectors; no training, locked or audio data."""
import argparse,copy,csv,hashlib,json,os,pathlib,random,sys,time
from training.evaluation.cer import normalize,edit_distance
from training.experiments.speaker_invariant_ctc import MANIFEST,sha
from training.experiments.projector_copy_teacher import CACHE,MODEL
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard

def selection(rows):
    dev=sorted((r["chars"] for r in rows if r["split"]=="dev" and r["condition"]=="real"))
    cuts=[dev[len(dev)*i//4] for i in (1,2,3)]
    rng=random.Random(330025)
    out=[]
    for split in ("fit","dev"):
        used={}
        for b in range(4):
            pool=[i for i,r in enumerate(rows) if r["split"]==split and r["condition"]=="real" and sum(r["chars"]>=x for x in cuts)==b]
            rng.shuffle(pool)
            assert len(pool)>=16
            for _ in range(16):
                i=min(pool,key=lambda i:used.get(rows[i]["speaker"],0))
                pool.remove(i);s=rows[i]["speaker"];used[s]=used.get(s,0)+1
                out.append({"index":i,"bin":b,"row":rows[i]})
    return dict(cache=CACHE,seed=330025,cuts=cuts,selected=out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("data","source","run","dest"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    p.add_argument("--arm",choices=("A","B"),required=True);a=p.parse_args()
    assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    os.umask(0o077);dest=a.dest;dest.mkdir(exist_ok=True)
    def guard():return evaluate_guard(resource_snapshot(dest),None)
    assert guard()["free_pct"]>=35
    assert sha(a.run/"cache-manifest.json")==CACHE and sha(a.source/"manifest.json")==MANIFEST
    src=json.loads((a.source/"manifest.json").read_text());rows=json.loads((a.run/"cache-manifest.json").read_text())["rows"]
    assert sha(a.data/"meta_train.csv")==src["metadata_sha"]["meta_train.csv"]
    sel=selection(rows);encoded=json.dumps(sel,sort_keys=True,ensure_ascii=False)
    m=dest/"selection.json"
    if m.exists():assert m.read_text()==encoded
    else:m.write_text(encoded)
    assert len(sel["selected"])==128 and not {x["row"]["speaker"] for x in sel["selected"]}&set(src["split_speakers"]["locked"])
    wanted={x["row"]["id"]:x["row"] for x in sel["selected"]}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:
        texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for i,t in texts.items():assert hashlib.sha256(t.encode()).hexdigest()==wanted[i]["text_sha"]
    root=a.data/"qwen-asr-vision";assert sha(root/"model/model.safetensors")==MODEL
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available()
    sys.path.insert(0,str(root/"late-vision-kd-20261223"));import qwen_head as q
    assert all(not p.requires_grad for p in q.model.parameters());device=torch.device("mps")
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
        def forward(self,x):
            n=x.size(1)*4;n=(n//100)*13+(n%100+7)//8
            x=F.interpolate(self.inp(self.norm(x)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
            i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
            x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
    def weights(d):
        h=hashlib.sha256()
        for k,t in d.items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    ck=a.run/f"{a.arm}-bridge-final.pt";cksha=sha(ck);d=torch.load(ck,map_location="cpu",weights_only=True)
    orig=weights(q.proj.state_dict());assert d["n"]==2080 and d["config"]["cache"]==CACHE and d["config"]["teacher"]==MODEL and d["config"]["arm"]==a.arm and d["original_projector_sha"]==orig
    bridge=Bridge();bridge.load_state_dict(d["bridge"]);bridge.eval().requires_grad_(False).to(device)
    vis=copy.deepcopy(q.proj);vis.load_state_dict(d["visual_projector"]);vis.eval().requires_grad_(False);del d
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (a.data/"cnvsrc2025-source/VSR/datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]
    cp=a.source/"A-visual-final.pt";assert sha(cp)=="53cd0e8b67ac3e998693addd5716fca0b3b92d549a2619e9300c4de01d3d44fd"
    d=torch.load(cp,map_location="cpu",weights_only=True);head=nn.Linear(768,len(chars));head.load_state_dict(d["head"]);head.eval().requires_grad_(False).to(device);del d
    folder=dest/a.arm;folder.mkdir(exist_ok=True)
    def rms(v):return float(v.float().square().mean().sqrt())
    with torch.inference_mode():
        for n,item in enumerate(sel["selected"],1):
            guard();i=item["index"];r=item["row"];ref=texts[r["id"]];path=folder/f"{i:04d}.json"
            if path.exists():
                v=json.loads(path.read_text());assert v["item"]==item and v["checkpoint_sha"]==cksha and v["ref"]==ref and v["edits"]==edit_distance(ref,v["pred"]);continue
            t=time.monotonic()
            d=torch.load(a.run/"features"/f"{i:04d}.pt",map_location="cpu",weights_only=True);assert d["row"]==r and d["cache_manifest_sha"]==CACHE
            f=d["f"].to(device);h=bridge(f);z=vis(h)
            lp=head(f)[0].float().log_softmax(-1);ctc=normalize("".join(chars[k] for k in lp.argmax(-1).unique_consecutive().tolist() if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
            pred,trunc=q.decode(z);pred=normalize(pred)
            if r["split"]=="dev":
                old=json.loads((a.run/f"{a.arm}-greedy"/f"{i:04d}.json").read_text())
                assert old["row"]==r and old["ref"]==ref and old["pred"]==pred and old["truncated"]==trunc
            ids=q.tok.encode(ref,add_special_tokens=False)+[q.eot];y=torch.tensor(ids,device=device)
            x=torch.cat((q.pre,z,q.suf,q.embed(ids[:-1])),dim=1)
            l=q.model(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits[0].float()
            assert l.shape[0]==len(ids)
            w=torch.ones_like(y,dtype=torch.float32);w[-1]=2
            ce=float((F.cross_entropy(l,y,reduction="none")*w).sum()/w.sum())
            kd=None
            if r["split"]=="fit":
                d=torch.load(a.run/"teacher"/f"{i:04d}.pt",map_location="cpu",weights_only=True);assert d["row"]==r and torch.equal(y.cpu(),d["ids"])
                top=F.log_softmax(l/2,dim=-1).gather(-1,d["top"].to(device));tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8).log();prob=d["p"].to(device)
                kd=float(4*((prob*(prob.clamp_min(1e-8).log()-torch.cat((top,tail),-1))).sum(-1)*w).sum()/w.sum())
            torch.mps.synchronize()
            v=dict(item=item,checkpoint_sha=cksha,ref=ref,pred=pred,edits=edit_distance(ref,pred),ctc=ctc,ctc_edits=edit_distance(ref,ctc),truncated=trunc,ce=ce,kd=kd,teacher_forced_accuracy=float((l.argmax(-1)==y).float().mean()),frames=f.shape[1],tokens=z.shape[1],ref_tokens=len(ids),f_rms=rms(f),h_rms=rms(h),z_rms=rms(z),seconds=time.monotonic()-t)
            assert all(torch.isfinite(torch.tensor(v[k])) for k in ("ce","f_rms","h_rms","z_rms"))
            tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(v,ensure_ascii=False));tmp.replace(path)
            if n%8==0 or n==1:print("DIAG",a.arm,n,128,guard(),flush=True);torch.mps.empty_cache()
    assert weights(q.proj.state_dict())==orig
    print("DIAG COMPLETE",a.arm,flush=True)
if __name__=="__main__":main()
