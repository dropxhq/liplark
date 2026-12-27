"""Exp62: fixed paired repetition scoring without model changes or forced EOS."""
import argparse,collections,fcntl,hashlib,importlib.util,json,os,pathlib,time
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_qwen_beam import ByteLevelTokens,search,repeated_character_excess
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.prefix_kv_batch import qwen_batch_provider
from training.experiments.recrop_scale_ctc import write
from training.experiments.projector_copy_teacher import MODEL

def load(p):return json.loads(p.read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();d,r=a.data,a.run
 os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0";guard(r,True)
 lock=(r/"eval.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available();device=torch.device("mps")
 m=load(d/"qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json");root=d/"qwen-asr-vision";qdir=root/"balanced-scale-8192-20261223";tok_path=root/"model/tokenizer.json";assert sha(tok_path)==m["provenance"]["qwen_tokenizer_sha"] and sha(root/"model/model.safetensors")==MODEL
 old=r.parent/"visual-bridge-transfer-20261227";ckp=old/"B-final.pt";vcp=root/"visual-deep-scale-20261226/B-train-final.pt"
 assert sha(ckp)=="a9632db82e8bbc29103eae8f81805c68cc711fe524f45bc161c011f78f336094" and sha(vcp)=="260fed3df1b658a98b826f34c66d402c194eaad854a7c55e3b41d0de01229bd3"
 assert load(old/"full-verified-summary.json")["checkpoint_sha"]==sha(ckp)
 fmf=r/"internal-feature-manifest.json";mf=r/"internal-dev-manifest.json";verified=load(r/"internal-cache-verified.json");assert verified["state"]=="verified" and verified["feature_manifest_sha"]==sha(fmf) and verified["manifest_sha"]==sha(mf)
 fr={x["index"]:x for x in load(fmf)["rows"]};rows=load(mf)["rows"];assert len(rows)==len(fr)==332
 bys=collections.defaultdict(list)
 for row in rows:
  if row["condition"]=="real":bys[row["speaker"]].append(row)
 assert len(bys)==15 and sum(map(len,bys.values()))==300
 # Pre-register two per speaker by seeded hash, with no prediction or reference-length selection.
 neg=[dict(x,condition="feature_shuffled") for s,v in sorted(bys.items()) for x in sorted(v,key=lambda x:hashlib.sha256(("620127:"+x["id"]).encode()).hexdigest())[:2]]
 rows=rows+neg
 cfg=dict(checkpoint_sha=sha(ckp),visual_sha=sha(vcp),manifest_sha=sha(mf),feature_manifest_sha=sha(fmf),model_sha=MODEL,beta=.3,width=4,k=16,max_decode=96,penalties=[0.,1.],shuffle_seed=620127,negative_indices=[x["index"] for x in neg],negative_type="encoded_frame_permutation_not_raw_pixel_shuffle")
 if (r/"eval-config.json").exists():assert load(r/"eval-config.json")==cfg
 else:write(r/"eval-config.json",cfg)
 class Bridge(nn.Module):
  def __init__(self):
   super().__init__();self.norm=nn.LayerNorm(768);self.inp=nn.Linear(768,512);self.conv=nn.Conv1d(512,512,5,padding=2,groups=4);self.attn=nn.MultiheadAttention(512,8,batch_first=True);self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,512));self.out=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,896))
  def forward(self,f):
   n=f.shape[1]*4;n=(n//100)*13+(n%100+7)//8
   x=F.interpolate(self.inp(self.norm(f)).transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2);x=x+self.conv(x.transpose(1,2)).transpose(1,2)
   i=torch.arange(n,device=x.device);mask=(i[:,None]-i[None,:]).abs()>12
   x=x+self.attn(x,x,x,attn_mask=mask,need_weights=False)[0];return self.out(x+self.ff(x))
 bridge=Bridge();ck=torch.load(ckp,map_location="cpu",weights_only=True);assert ck["n"]==12672;bridge.load_state_dict(ck["bridge"],strict=True);del ck;bridge.to(device).eval().requires_grad_(False)
 ns=torch.load(vcp,map_location="cpu",weights_only=True,mmap=True);assert ns["n"]==41472;weight=ns["head"]["weight"].clone().float();bias=ns["head"]["bias"].clone().float();del ns
 imp=importlib.util.spec_from_file_location("prefix_qwen_native",qdir/"qwen_head.py");q=importlib.util.module_from_spec(imp);imp.loader.exec_module(q);assert not any(x.requires_grad for x in q.model.parameters())
 def digest(module):
  h=hashlib.sha256()
  for k,v in module.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 before=(digest(bridge),digest(q.proj))
 mapper=ByteLevelTokens(load(tok_path));charids={c:i for i,c in enumerate(m["chars"])}
 out=r/"paired";out.mkdir(exist_ok=True)
 def decode(context,lp,row,penalty):
  ne=0;best_eos=None
  def audit(prefix,logits,options):
   nonlocal ne,best_eos
   for token,val in options:
    if token in q.stop_ids:ne+=1;best_eos=val if best_eos is None else max(best_eos,val)
  scorer=IncrementalPrefixScorer(lp.tolist());torch.mps.synchronize();t=time.monotonic()
  b,stats=search(None,mapper,scorer,charids,q.stop_ids,beta=.3,beam_width=4,candidate_k=16,max_steps=96,batch_topk=qwen_batch_provider(q,context,lambda:guard(r),audit=audit),repetition_penalty=penalty)
  torch.mps.synchronize();pred=normalize(q.tok.decode(list(b.tokens),skip_special_tokens=True) if b else "")
  if b and not b.pending:assert pred==normalize(b.text)
  return dict(pred=pred,tokens=list(b.tokens) if b else [],finished=bool(b and b.finished),exhausted=b is None,incomplete_utf8=bool(b and b.pending),stats=stats,edits=edit_distance(row["ref"],pred),seconds=time.monotonic()-t,repeat_excess=repeated_character_excess(pred),eos_topk_count=ne,best_eos_logp=best_eos,ctc_prefix_labels=len(b.state.labels) if b else 0)
 with torch.inference_mode():
  # Independent actual parity with one preregistered previous baseline row, not used to tune or score.
  if not (r/"parity.json").exists():
   idx=544;row=next(x for x in m["rows"] if x["index"]==idx);path=old/"dev-features"/f"{idx:04d}.pt";f=torch.load(path,map_location="cpu",weights_only=True)["f"]
   ref=load(old/"B-dev"/f"{idx:04d}.json");assert sha(path)==ref["feature_sha"]
   lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float();z=q.proj(bridge(f.to(device)));context=torch.cat((q.pre,z,q.suf),dim=1)
   new=decode(context,lp,row,0.);prev=ref["output"]
   assert all(new[k]==prev[k] for k in ("pred","tokens","finished","edits","stats"))
   write(r/"parity.json",dict(state="passed",index=idx,checkpoint_sha=sha(ckp),original_output_sha=sha(old/"B-dev"/f"{idx:04d}.json")));print("PARITY PASS",flush=True)
  for row in rows:
   guard(r);i=row["index"];rec=fr[i];fpath=r/"internal-features"/f"{i:04d}.pt";dst=out/f'{row["condition"]}-{i:04d}.json'
   assert sha(fpath)==rec["feature_sha"]
   if dst.exists():
    x=load(dst);assert x["config"]==cfg and x["feature_sha"]==rec["feature_sha"] and x["id"]==row["id"];continue
   f=torch.load(fpath,map_location="cpu",weights_only=True)["f"]
   if row["condition"]=="feature_shuffled":f=f[:,torch.randperm(f.shape[1],generator=torch.Generator().manual_seed(620127+i))]
   lp=F.linear(f.float(),weight,bias)[0].double().log_softmax(-1).float();z=q.proj(bridge(f.to(device)));context=torch.cat((q.pre,z,q.suf),dim=1)
   arms=[decode(context,lp,row,penalty) for penalty in cfg["penalties"]]
   write(dst,dict(config=cfg,index=i,id=row["id"],condition=row["condition"],ref_sha=hashlib.sha256(row["ref"].encode()).hexdigest(),feature_sha=rec["feature_sha"],arms=arms))
   print("PAIR",len(list(out.glob("*.json"))),len(rows),row["condition"],i,[x["edits"] for x in arms],[x["finished"] for x in arms],flush=True);torch.mps.empty_cache()
 assert len(list(out.glob("*.json")))==len(rows)==362 and before==(digest(bridge),digest(q.proj)) and all(v.grad is None for v in q.model.parameters());write(r/"eval-completed.json",dict(state="complete",count=362,config=cfg));print("COMPLETE",flush=True)
if __name__=="__main__":main()
