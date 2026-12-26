"""Experiment 32 preparation: frozen 31-A visual encoder, speaker-separated fit/dev only."""
import argparse,hashlib,io,json,os,pathlib,subprocess,sys,tempfile,time,zipfile
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
from training.experiments.speaker_invariant_ctc import MANIFEST,sha
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--source",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077); assert os.getpriority(os.PRIO_PROCESS,0)>=15 and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
    run=a.run;run.mkdir(exist_ok=True)
    def guard():return evaluate_guard(resource_snapshot(run),None)
    assert guard()["free_pct"]>=35
    assert sha(a.source/"manifest.json")==MANIFEST;m=json.loads((a.source/"manifest.json").read_text())
    summary=json.loads((a.source/"visual-ac-verified-summary.json").read_text());assert summary["manifest_sha"]==MANIFEST
    ckpt=a.source/"A-visual-final.pt"; cksha=sha(ckpt);assert cksha==summary["arms"]["A"]["checkpoint_sha"]
    fit=m["sets"]["fit_real"];fitstill=m["sets"]["fit_still_source"];dev=m["sets"]["dev_real"];devstill=m["sets"]["dev_still_source"]
    assert list(map(len,(fit,fitstill,dev,devstill)))==[2048,32,300,32]
    assert not {x["speaker"] for x in fit+fitstill}&{x["speaker"] for x in dev+devstill}
    rows=[]
    for subset,records,condition in (("fit",fit,"real"),("fit",fitstill,"still"),("dev",dev,"real"),("dev",devstill,"still"),("dev",dev[::5],"shuffled")):
        rows.extend(dict(x,split=subset,condition=condition) for x in records)
    assert len(rows)==2472 and len({(x["split"],x["id"],x["condition"]) for x in rows})==len(rows)
    cfg=dict(source_manifest=MANIFEST,visual_sha=cksha,rows=rows,feature="96x96_center88_grey_CNV2025_f32",shuffle_seed=20261222)
    f=run/"cache-manifest.json";s=json.dumps(cfg,sort_keys=True,ensure_ascii=False)
    if f.exists():assert f.read_text()==s
    else:f.write_text(s)
    cfgsha=sha(f);folder=run/"features";folder.mkdir(exist_ok=True)
    import torch,cv2,numpy as np,yaml
    from torch import nn
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1);assert torch.backends.mps.is_available()
    device=torch.device("mps");src=a.data/"cnvsrc2025-source/VSR";sys.path.insert(0,str(src));sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    chars=["<blank>",*dict.fromkeys(s.split()[0] for s in (src/"datamodule/char_units.txt").read_text().splitlines() if s.strip()),"<eos>"]
    original=a.data/"cnvsrc2025-multi.pth";assert sha(original)=="577cd9558eea111683a406bc25d69c7161cdb79534c2273fc0d0f044c356231c"
    model=E2E(len(chars),argparse.Namespace(**yaml.safe_load((src/"conf/test_cnvsrc-multi.yaml").read_text())["model"]["visual_backbone"]));model.load_state_dict(torch.load(original,weights_only=True,map_location="cpu"),strict=True)
    enc=model.encoder;head=model.ctc.ctc_lo;del model
    ck=torch.load(ckpt,weights_only=True,map_location="cpu");assert ck["n"]==2080 and ck["config"]["manifest"]==MANIFEST and ck["config"]["arm"]=="A";nn.ModuleList(list(enc.encoders)[-2:]).load_state_dict(ck["blocks"],strict=True);head.load_state_dict(ck["head"],strict=True);del ck
    enc.eval().requires_grad_(False).to(device);head.eval().requires_grad_(False).to(device);guard()
    print("loaded verified A",cfgsha,flush=True)
    with tempfile.TemporaryDirectory(dir=run) as tmp,zipfile.ZipFile(a.data/"processed_train.zip") as z,torch.inference_mode():
        for j,r in enumerate(rows):
            guard();fn=folder/f"{j:04d}.pt"
            if fn.exists():
                v=torch.load(fn,map_location="cpu",weights_only=True);assert v["cache_manifest_sha"]==cfgsha and v["row"]==r and v["f"].dtype==torch.float32 and v["f"].shape[-1]==768;del v;continue
            path=pathlib.Path(tmp)/"v.mp4";path.write_bytes(z.read(f"processed_train/{r['id']}.mp4"));cap=cv2.VideoCapture(str(path));frames=[]
            try:
                assert 24.5<=cap.get(cv2.CAP_PROP_FPS)<=25.5
                while True:
                    ok,bgr=cap.read()
                    if not ok:break
                    g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);assert g.shape==(96,96);frames.append(g[4:92,4:92])
            finally:cap.release()
            assert frames
            if r["condition"]=="still":frames=[frames[0]]*75
            elif r["condition"]=="shuffled":frames=[frames[k] for k in np.random.default_rng(20261222).permutation(len(frames))]
            x=torch.from_numpy(np.stack(frames)).float().div_(255).sub_(.421).div_(.165)[None,:,None].to(device)
            feature,_=enc(x,None);assert feature.shape==(1,len(frames),768) and torch.isfinite(feature).all()
            v=dict(cache_manifest_sha=cfgsha,row=r,f=feature.detach().cpu().float());tmpf=fn.with_suffix(".tmp");torch.save(v,tmpf);tmpf.replace(fn)
            if j%32==0 or j+1==len(rows):print("CACHE",j+1,len(rows),guard(),flush=True);torch.mps.empty_cache()
    print("CACHE COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
