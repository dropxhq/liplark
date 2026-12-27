"""Exp61: regenerate matched fit and development features with Exp60B."""
import argparse,csv,fcntl,hashlib,json,os,pathlib,sys,tempfile,time,zipfile
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
def load(p):return json.loads(p.read_text())
def write(p,obj):
 t=p.with_suffix(".tmp");t.write_text(json.dumps(obj,ensure_ascii=False));t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
 os.umask(0o077);d,r=a.data,a.run;guard(r,True);assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
 lock=(r/"cache.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import torch,cv2,numpy as np,yaml
 from torch import nn
 torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1);dev=torch.device("mps")
 root=d/"qwen-asr-vision";deep=root/"visual-deep-scale-20261226";src=d/"raw-face-20261225";old=src/"bridge-multiepoch-20261226/train-manifest.json";rec=src/"crop-parity-fixed647-20261225";anchor=root/"ctc-prefix-fusion-20261224/manifest.json"
 m=load(anchor);manifest=load(old);assert manifest["state"]=="verified" and len(manifest["rows"])==6168
 native=d/"cnvsrc2025-multi.pth";delta=root/"ctc-scale-attn-20261223/new_final.pt";b=deep/"B-train-final.pt"
 assert sha(anchor)=="83116ebac59e861f541af52df1623310ec5f8cf10a3358d19b42f081a7e72271" and sha(native)==m["provenance"]["native_checkpoint_sha"] and sha(delta)==m["provenance"]["enhanced_checkpoint_sha"] and sha(b)=="260fed3df1b658a98b826f34c66d402c194eaad854a7c55e3b41d0de01229bd3"
 source=d/"cnvsrc2025-source/VSR";sys.path.insert(0,str(source));sys.path.append(str(d/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
 from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
 model=E2E(len(m["chars"]),argparse.Namespace(**yaml.safe_load((source/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]))
 model.load_state_dict(torch.load(native,weights_only=True,map_location="cpu"),strict=True)
 ck=torch.load(delta,weights_only=True,map_location="cpu");vp=dict(model.encoder.named_parameters())
 with torch.no_grad():
  for k,v in ck["vision"].items():vp[k].copy_(v)
 del ck,vp
 ck=torch.load(b,weights_only=True,map_location="cpu");assert ck["n"]==41472 and ck["config"]["depth"]==4
 enc=model.encoder;head=model.ctc.ctc_lo
 nn.ModuleList(list(enc.encoders)[-4:]).load_state_dict(ck["blocks"],strict=True);head.load_state_dict(ck["head"],strict=True)
 del ck,model
 enc.eval().requires_grad_(False).to(dev);head.eval().requires_grad_(False).to(dev)
 fit=set(load(root/"speaker-invariant-20261225/manifest.json")["split_speakers"]["fit"])
 with (d/"meta_train.csv").open(encoding="utf-8-sig") as f:txt={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f)}
 fmfile=rec/"recrop-feature-manifest.json";assert sha(fmfile)=="b377e0857de815d1d182a6fe890775708e318e56e69efbc230c2aaff148d16b3"
 fm={x["index"]:x for x in load(fmfile)["rows"]}
 conf=dict(anchor_sha=sha(anchor),train_manifest_sha=sha(old),checkpoint_sha=sha(b),recrop_manifest_sha=sha(fmfile),permutation_seed=20261222)
 def encode(arr):
  x=torch.from_numpy(arr.copy()).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(dev);f,_=enc(x,None);assert f.shape==(1,len(arr),768) and torch.isfinite(f).all();return f.cpu()
 def ctc(f):
  ix=head(f.to(dev))[0].argmax(-1).unique_consecutive().tolist()
  return normalize("".join(m["chars"][k] for k in ix if 0<k<len(m["chars"])-1).replace("<unk>","□").replace("<space>"," ").replace("▁"," "))
 def save(folder,row,f,source_sha,placeholder=False):
  assert torch.isfinite(f).all()
  idx=row["index"];pth=folder/f"{idx:04d}.pt";meta=folder/f"{idx:04d}.json"
  obj=dict(index=idx,f=f,frames=f.shape[1],source_sha=source_sha,config=conf)
  tmp=pth.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(pth)
  o=dict(index=idx,id=row["id"],condition=row["condition"],frames=f.shape[1],feature_sha=sha(pth),source_sha=source_sha,config=conf,ctc_pred=ctc(f),placeholder=placeholder);write(meta,o);return o
 def existing(folder,row,source_sha):
  meta=folder/f'{row["index"]:04d}.json'
  if not meta.exists():return None
  o=load(meta);assert o["config"]==conf and o["id"]==row["id"] and o["source_sha"]==source_sha and o["feature_sha"]==sha(meta.with_suffix(".pt"));return o
 def read_video(path,still):
  cap=cv2.VideoCapture(str(path));out=[]
  try:
   assert 24.5<=cap.get(cv2.CAP_PROP_FPS)<=25.5
   while True:
    ok,bgr=cap.read()
    if not ok:break
    g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);assert g.shape==(96,96);out.append(g[4:92,4:92].copy())
    if still:break
  finally:cap.release()
  return np.stack(out*75 if still else out)
 train=r/"fit-features";devout=r/"dev-features";train.mkdir(exist_ok=True);devout.mkdir(exist_ok=True)
 with torch.inference_mode():
  # Evaluate dev first: the 553 genuine clips must exactly reproduce Exp60B paired CTC.
  records=[];audit=0
  for j,row in enumerate(m["rows"]):
   guard(r);q=fm[row["index"]];i=row["id"].removesuffix("-still");path=rec/(i+".npz");placeholder=not path.exists()
   if placeholder:
    assert row["condition"]=="still" and i in ("still_01","still_02","still_03")
    oldf=rec/"recrop-features"/f'{row["index"]:04d}.pt';ss=sha(oldf);assert ss==q["feature_sha"]
   else:ss=sha(path);assert ss==q["source_sha"]
   o=existing(devout,row,ss)
   if o is None:
    if placeholder:f=torch.load(oldf,weights_only=True,map_location="cpu")["f"]
    else:
     with np.load(path,allow_pickle=False) as z:
      arr=z["raw"]
      if row["condition"]=="still":arr=np.repeat(arr[:1],75,axis=0)
      if row["condition"]=="shuffled":arr=arr[np.random.default_rng(20261222).permutation(len(arr))]
      f=encode(arr)
    assert f.shape==(1,q["frames"],768);o=save(devout,row,f,ss,placeholder)
   ref=deep/"B-ctc-dev"/f'official-{row["index"]:04d}.json'
   if ref.exists():assert o["ctc_pred"]==load(ref)["pred"],(row["index"],o["ctc_pred"],load(ref)["pred"]);audit+=1
   records.append(o)
   if j%16==0:print("DEV",j+1,audit,flush=True);torch.mps.empty_cache()
  assert audit==553 and len(records)==647
  write(r/"dev-feature-manifest.json",dict(config=conf,rows=records,paired_ctc_matches=audit));print("DEV COMPLETE",audit,flush=True)
  records=[]
  with zipfile.ZipFile(d/"processed_train.zip") as z,tempfile.TemporaryDirectory(dir=r) as tmp:
   path=pathlib.Path(tmp)/"v.mp4"
   for j,item in enumerate(manifest["rows"]):
    guard(r);row=item["row"];i=row["id"].removesuffix("-still");assert row["split"]=="train" and i.split("_")[0] in fit and (row["condition"]=="still" or row["ref"]==txt[i])
    raw=z.read(f"processed_train/{i}.mp4");ss=hashlib.sha256(raw).hexdigest();o=existing(train,row,ss)
    if o is None:
     path.write_bytes(raw);arr=read_video(path,row["condition"]=="still");assert len(arr)==item["frames"];o=save(train,row,encode(arr),ss)
    records.append(o)
    if j%32==0:print("FIT",j+1,flush=True);torch.mps.empty_cache()
  assert len(records)==6168;write(r/"fit-feature-manifest.json",dict(config=conf,rows=records));print("CACHE COMPLETE",len(records),flush=True)
if __name__=="__main__":main()
