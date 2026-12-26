"""Experiment32: matched fixed CTC-prefix fusion using frozen 31-A CTC."""
import argparse,copy,csv,hashlib,json,os,pathlib,sys,time
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.experiments.speaker_invariant_ctc import MANIFEST,sha
from training.experiments.projector_copy_teacher import CACHE,MODEL
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
VISUAL="53cd0e8b67ac3e998693addd5716fca0b3b92d549a2619e9300c4de01d3d44fd"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("data","source","run"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    p.add_argument("--arm",choices=["A","B"],required=True);p.add_argument("--phase",choices=["smoke","full"],required=True);a=p.parse_args()
    run=a.run;os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    def guard():return evaluate_guard(resource_snapshot(run),None)
    assert guard()["free_pct"]>=35
    mfile=run/"cache-manifest.json";assert sha(mfile)==CACHE
    m=json.loads(mfile.read_text());assert m["source_manifest"]==MANIFEST and m["visual_sha"]==VISUAL
    rows=m["rows"];assert len(rows)==2472 and all(r["split"]=="dev" for r in rows[2080:])
    source=a.source/"manifest.json";assert sha(source)==MANIFEST
    assert sha(a.data/"meta_train.csv")==json.loads(source.read_text())["metadata_sha"]["meta_train.csv"]
    wanted={r["id"]:r for r in rows[2080:]}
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
    device=torch.device("mps");assert all(not p.requires_grad for p in q.model.parameters())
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
    ck=run/f"{a.arm}-bridge-final.pt";cksha=sha(ck);d=torch.load(ck,map_location="cpu",weights_only=True)
    original_sha=weights(q.proj.state_dict());assert d["n"]==2080 and d["config"]["cache"]==CACHE and d["config"]["teacher"]==MODEL and d["original_projector_sha"]==original_sha
    assert d["config"]["arm"]==a.arm and (weights(d["visual_projector"])!=original_sha)==(a.arm=="B")
    bridge=Bridge();bridge.load_state_dict(d["bridge"],strict=True);bridge.eval().requires_grad_(False).to(device)
    vis=copy.deepcopy(q.proj);vis.load_state_dict(d["visual_projector"],strict=True);vis.eval().requires_grad_(False)
    training_config=d["config"];del d
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (a.data/"cnvsrc2025-source/VSR/datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]
    cp=a.source/"A-visual-final.pt";assert sha(cp)==VISUAL
    d=torch.load(cp,map_location="cpu",weights_only=True);assert d["n"]==2080 and d["config"]["arm"]=="A" and d["config"]["manifest"]==MANIFEST
    head=nn.Linear(768,len(chars));head.load_state_dict(d["head"],strict=True);head.eval().requires_grad_(False).to(device);del d
    char_ids={c:i for i,c in enumerate(chars)};assert "<unk>" in char_ids
    tok=root/"model/tokenizer.json";mapper=ByteLevelTokens(json.loads(tok.read_text()))
    config=dict(cache=CACHE,visual_sha=VISUAL,model=MODEL,checkpoint_sha=cksha,training_config=training_config,tokenizer_sha=sha(tok),beta=.3,width=4,k=16,steps=96,length_penalty=0.,max_zero_extensions=2)
    folder=run/f"{a.arm}-fusion";folder.mkdir(exist_ok=True)
    indexes=[2080,2380,2412] if a.phase=="smoke" else list(range(2080,2472))
    with torch.inference_mode():
        for i in indexes:
            guard();r=rows[i];path=folder/f"{i:04d}.json"
            ref="" if r["condition"]=="still" else texts[r["id"]]
            g=json.loads((run/f"{a.arm}-greedy"/f"{i:04d}.json").read_text());assert g["row"]==r and g["config"]==training_config and g["ref"]==ref
            if path.exists():
                v=json.loads(path.read_text());assert v["row"]==r and v["config"]==config and v["ref"]==ref and v["edits"]==edit_distance(ref,v["pred"])
                continue
            f=torch.load(run/"features"/f"{i:04d}.pt",map_location="cpu",weights_only=True);assert f["row"]==r and f["cache_manifest_sha"]==CACHE
            f=f["f"].to(device);lp=head(f)[0].float().log_softmax(-1);assert lp.shape==(f.shape[1],len(chars)) and torch.isfinite(lp).all()
            native=lp.argmax(-1).unique_consecutive().tolist();ctc=normalize("".join(chars[k] for k in native if 0<k<len(chars)-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
            scorer=IncrementalPrefixScorer(lp.cpu().tolist())
            z=vis(bridge(f));context=torch.cat((q.pre,z,q.suf),dim=1);torch.mps.synchronize();start=time.monotonic()
            provider=qwen_batch_provider(q,context,guard);b,stats=search(None,mapper,scorer,char_ids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=provider)
            torch.mps.synchronize();sec=time.monotonic()-start
            pred=q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else ""
            if b and not b.pending:assert normalize(pred)==normalize(b.text)
            pred=normalize(pred)
            v=dict(row=r,config=config,ref=ref,pred=pred,edits=edit_distance(ref,pred),chars=len(ref),ctc_pred=ctc,ctc_edits=edit_distance(ref,ctc),tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,seconds=sec)
            tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(v,ensure_ascii=False));tmp.replace(path)
            if a.phase=="smoke" or (i-2080)%16==0:print("FUSION",a.arm,a.phase,i-2079,392,guard(),flush=True);torch.mps.empty_cache()
    assert weights(q.proj.state_dict())==original_sha
    print("FUSION COMPLETE",a.arm,a.phase,len(indexes),flush=True)
if __name__=="__main__":main()
