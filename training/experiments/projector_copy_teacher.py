"""Experiment32: offline native Qwen audio logits for fit-real only."""
import argparse,csv,hashlib,io,json,os,pathlib,sys,wave,zipfile
from training.evaluation.cer import normalize
from training.experiments.speaker_invariant_ctc import MANIFEST,sha
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard

CACHE="c2f1164abfcc0f9e6c73bd94a0a6f835edea26f8d106889baddda7b8700f8afc"
MODEL="d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("data","source","run"):p.add_argument("--"+n,type=pathlib.Path,required=True)
    a=p.parse_args();run=a.run;os.umask(0o077)
    assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    def guard():return evaluate_guard(resource_snapshot(run),None)
    assert guard()["free_pct"]>=35
    mfile=run/"cache-manifest.json";assert sha(mfile)==CACHE
    m=json.loads(mfile.read_text());assert m["source_manifest"]==MANIFEST
    assert json.loads((run/"cache-verified.json").read_text())["manifest_sha"]==CACHE
    rows=m["rows"][:2048];assert all(r["split"]=="fit" and r["condition"]=="real" for r in rows)
    assert len({r["id"] for r in rows})==2048
    src=a.source/"manifest.json";assert sha(src)==MANIFEST
    source=json.loads(src.read_text());assert sha(a.data/"meta_train.csv")==source["metadata_sha"]["meta_train.csv"]
    assert not {r["speaker"] for r in rows}&set(source["split_speakers"]["dev"]+source["split_speakers"]["locked"])
    wanted={r["id"]:r for r in rows}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:
        texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==set(wanted)
    for i,t in texts.items():assert hashlib.sha256(t.encode()).hexdigest()==wanted[i]["text_sha"]
    root=a.data/"qwen-asr-vision";assert sha(root/"model/model.safetensors")==MODEL
    spec=dict(cache_manifest_sha=CACHE,teacher_sha=MODEL,temperature=2.0,topk=64,tail=True,normalization="NFKC_no_space_no_punctuation",source="native audio fit only")
    dest=run/"teacher";dest.mkdir(exist_ok=True)
    config=run/"teacher-config.json";encoded=json.dumps(spec,sort_keys=True)
    if config.exists():assert config.read_text()==encoded
    else:config.write_text(encoded)
    import torch,numpy as np
    from torch.nn import functional as F
    torch.set_num_threads(2);torch.set_num_interop_threads(1);assert torch.backends.mps.is_available()
    sys.path.insert(0,str(root/"late-vision-kd-20261223"))
    from qwen_head import model,proj,tok,eot,pre,suf,embed
    from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
    device=torch.device("mps");teacher=model.model.audio_tower.eval().requires_grad_(False).to(device)
    model.eval().requires_grad_(False);assert all(not p.requires_grad for p in model.parameters())
    fe=Qwen3ASRFeatureExtractor(**json.loads((root/"model/processor_config.json").read_text())["feature_extractor"])
    def validate(v,r,ids):
        assert v["row"]==r and v["config"]==spec and torch.equal(v["ids"],torch.tensor(ids))
        assert v["top"].shape==(len(ids),64) and v["p"].shape==(len(ids),65)
        assert torch.isfinite(v["p"]).all() and (v["p"]>=0).all() and torch.allclose(v["p"].sum(-1),torch.ones(len(ids)),atol=1e-6)
    with torch.inference_mode(),zipfile.ZipFile(a.data/"processed_train.zip") as z:
        for j,r in enumerate(rows):
            guard();path=dest/f"{j:04d}.pt";ids=tok.encode(texts[r["id"]],add_special_tokens=False)+[eot]
            if path.exists():
                validate(torch.load(path,map_location="cpu",weights_only=True),r,ids);continue
            with wave.open(io.BytesIO(z.read(f"processed_train/{r['id']}.wav"))) as w:
                assert w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2
                y=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768.
            x=fe(y,sampling_rate=16000,padding="longest",return_tensors="pt",return_attention_mask=True)
            mask=x.attention_mask.to(device,torch.long)
            h=teacher(input_features=x.input_features.to(device,torch.float32),input_features_mask=mask).last_hidden_state
            n=int(mask.sum());assert h.shape==((n//100)*13+(n%100+7)//8,896) and torch.isfinite(h).all()
            h=h.half().float()[None];x=torch.cat((pre,proj(h),suf,embed(ids[:-1])),dim=1)
            logits=model(inputs_embeds=x,use_cache=False,logits_to_keep=len(ids)).logits.float()[0]
            lp=F.log_softmax(logits/2.,-1);top,idx=lp.topk(64,dim=-1);tail=(1-top.exp().sum(-1,keepdim=True)).clamp_min(1e-8)
            prob=torch.cat((top.exp(),tail),-1);prob/=prob.sum(-1,keepdim=True)
            v=dict(row=r,config=spec,ids=torch.tensor(ids),top=idx.cpu(),p=prob.cpu());validate(v,r,ids)
            tmp=path.with_suffix(".tmp");torch.save(v,tmp);tmp.replace(path)
            if j%16==0 or j+1==len(rows):print("TEACHER",j+1,len(rows),guard(),flush=True);torch.mps.empty_cache()
    print("TEACHER COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
