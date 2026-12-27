"""CUDA same-device Exp63 eval (incumbent, pooled A, full-memory B), no fitting."""
import argparse,collections,hashlib,json,os,pathlib,time
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search,repeated_character_excess
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.experiments.recrop_scale_ctc import write
from training.experiments.projector_copy_teacher import MODEL
from training.evaluation.cuda_native_runtime import load_qwen,CudaGuard

def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--phase",choices=["smoke","internal"],required=True);a=p.parse_args();d,r=a.data,a.run
 os.umask(0o077);r.mkdir(parents=True,exist_ok=True);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard=CudaGuard(r);guard(True)
 import torch
 from torch import nn
 from torch.nn import functional as F
 from training.experiments.cif_query import Count,CIFQueryBridge
 torch.set_num_threads(2);torch.set_num_interop_threads(1);device=torch.device("cuda:0");torch.set_float32_matmul_precision("highest")
 root=d/"qwen-asr-vision";old=r.parent/"visual-bridge-transfer-20261227";inner=r.parent/"repetition-grounding-20261227"
 m=load(root/"ctc-prefix-fusion-20261224/manifest.json");tokpath=root/"model/tokenizer.json";vcp=root/"visual-deep-scale-20261226/B-train-final.pt";ckp=old/"B-final.pt"
 assert sha(ckp)=="a9632db82e8bbc29103eae8f81805c68cc711fe524f45bc161c011f78f336094" and sha(vcp)=="260fed3df1b658a98b826f34c66d402c194eaad854a7c55e3b41d0de01229bd3"
 assert sha(root/"model/model.safetensors")==MODEL and sha(tokpath)==m["provenance"]["qwen_tokenizer_sha"]
 mf=inner/"internal-dev-manifest.json"; fm=inner/"internal-feature-manifest.json"; ver=load(inner/"internal-cache-verified.json")
 assert ver["state"]=="verified" and ver["feature_manifest_sha"]==sha(fm) and ver["manifest_sha"]==sha(mf)
 rows=load(mf)["rows"];fr={x["index"]:x for x in load(fm)["rows"]};assert len(rows)==len(fr)==332
 bys=collections.defaultdict(list)
 for x in rows:
  if x["condition"]=="real":bys[x["speaker"]].append(x)
 assert len(bys)==15 and sum(map(len,bys.values()))==300
 neg=[dict(x,condition="feature_shuffled") for s,v in sorted(bys.items()) for x in sorted(v,key=lambda x:hashlib.sha256(("620127:"+x["id"]).encode()).hexdigest())[:2]]
 if a.phase=="smoke":
  real=[x for x in rows if x["condition"]=="real"];still=[x for x in rows if x["condition"]=="still"]
  # selected by ID and frame count, no scored-prediction selection
  rows=[real[0],max(real,key=lambda x:fr[x["index"]]["frames"]),still[0]]
 else:rows+=neg
 ns=torch.load(vcp,map_location="cpu",weights_only=True,mmap=True);assert ns["n"]==41472;weight=ns["head"]["weight"].clone().float();bias=ns["head"]["bias"].clone().float();del ns
 class Bridge(nn.Module):
  def __init__(self):
   super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
  def forward(self,f):
   n=f.shape[1]*4;n=(n//100)*13+(n%100+7)//8;x=F.interpolate(self.inp(self.norm(f)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2);i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12;x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
 b=Bridge();ck=torch.load(ckp,map_location="cpu",weights_only=True);assert ck["n"]==12672;b.load_state_dict(ck["bridge"],strict=True);del ck
 models=[b.to(device).eval().requires_grad_(False)];checkpoints=[sha(ckp)]
 if a.phase=="internal":
  cv=load(r/"count-verified.json");cp=r/"count.pt";assert sha(cp)==cv["checkpoint_sha"] and cv["steps"]==1024
  sc=[load(r/f"{arm}-smoke-result.json") for arm in ("A","B")];assert sc[0]["initial_sha"]==sc[1]["initial_sha"]
  for arm in ("A","B"):
   path=r/f"{arm}-final.pt";ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["n"]==6336 and ck["config"]["count_sha"]==sha(cp) and ck["config"]["arm"]==arm and ck["config"]["bridge_sha"]==sha(ckp)
   c=Count();c.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["count"],strict=True)
   z=CIFQueryBridge(arm,c,weight,bias);z.load_state_dict(ck["bridge"],strict=True);models.append(z.to(device).eval().requires_grad_(False));checkpoints.append(sha(path));del ck
 q=load_qwen(root/"model");mapper=ByteLevelTokens(load(tokpath));charids={c:i for i,c in enumerate(m["chars"])}
 cfg=dict(phase=a.phase,device=torch.cuda.get_device_name(0),torch=torch.__version__,checkpoints=checkpoints,visual_sha=sha(vcp),model_sha=MODEL,manifest_sha=sha(mf),feature_sha=sha(fm),beta=.3,width=4,k=16,max_decode=96,penalty=0,negative_indices=[x["index"] for x in neg],seed=620127)
 out=r/("cuda-smoke" if a.phase=="smoke" else "cuda-internal");out.mkdir(exist_ok=True)
 def decode(model,f,lp,row):
  torch.cuda.synchronize();ts=time.monotonic();z=q.proj(model(f));context=torch.cat((q.pre,z,q.suf),dim=1);scorer=IncrementalPrefixScorer(lp.tolist());bb,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,guard))
  torch.cuda.synchronize();pred=normalize(q.tok.decode(list(bb.tokens),skip_special_tokens=True) if bb else "")
  if bb and not bb.pending:assert pred==normalize(bb.text)
  return dict(pred=pred,tokens=list(bb.tokens) if bb else [],finished=bool(bb and bb.finished),edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-ts,repeat_excess=repeated_character_excess(pred),visual_tokens=z.shape[1],memory=getattr(model,"metrics",{}),stats=stats)
 with torch.inference_mode():
  for row in rows:
   guard();i=row["index"];rec=fr[i];fp=inner/"internal-features"/f"{i:04d}.pt";dst=out/f'{row["condition"]}-{i:04d}.json';assert sha(fp)==rec["feature_sha"]
   if dst.exists():
    x=load(dst);assert x["config"]==cfg and x["feature_sha"]==rec["feature_sha"] and x["id"]==row["id"];continue
   f=torch.load(fp,map_location="cpu",weights_only=True)["f"].float()
   if row["condition"]=="feature_shuffled":f=f[:,torch.randperm(f.shape[1],generator=torch.Generator().manual_seed(620127+i))]
   lp=F.linear(f,weight,bias)[0].double().log_softmax(-1).float()
   arms=[decode(model,f.to(device),lp,row) for model in models]
   if len(arms)==3:assert arms[1]["visual_tokens"]==arms[2]["visual_tokens"] and arms[1]["memory"]["memory"]==arms[1]["visual_tokens"] and arms[2]["memory"]["memory"]==f.shape[1]
   write(dst,dict(config=cfg,index=i,id=row["id"],condition=row["condition"],ref_sha=hashlib.sha256(row["ref"].encode()).hexdigest(),feature_sha=rec["feature_sha"],arms=arms))
   print("CUDA",len(list(out.glob("*.json"))),len(rows),row["condition"],i,[x["edits"] for x in arms],[x["finished"] for x in arms],guard.metrics,flush=True);torch.cuda.empty_cache()
 assert len(list(out.glob("*.json")))==len(rows);write(r/f"cuda-{a.phase}-complete.json",dict(state="complete",count=len(rows),config=cfg,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
if __name__=="__main__":main()
