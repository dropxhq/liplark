#!/usr/bin/env python3
"""Rehome the legacy Chinese-LiPS research directory without losing provenance.

Same-device rename + relative compatibility links; never delete or overwrite.
Use --preview first; do not run while a training or replication job reads source.
The official directory contains only official downloaded files (plus OS metadata).
"""
import argparse, hashlib, json, os, pathlib, re, time
from collections import Counter
ROOT=pathlib.Path(__file__).resolve().parents[1]
OFFICIAL={"README.md",".gitattributes",".DS_Store","image.zip","meta_all.csv","meta_train.csv","meta_valid.csv","meta_test.csv","meta_test.json","processed_train.zip","processed_val.zip","processed_test.zip","test.zip","val.zip",*(f"train.z{i:02d}" for i in range(1,9))}
EXTERNAL={
 "cnvsrc2025-multi.pth":"CNVSRC/2025-multi.pth",
 "qwen-asr-vision/model":"Qwen/Qwen3-ASR-0.6B-hf",
 "qwen25vl-verify/model":"Qwen/Qwen2.5-VL",
 "qwen-asr-vision/speaker-invariant-20261225/aligner-model":"Qwen/Qwen3-ForcedAligner-0.6B",
 "qwen-asr-vision/qwen3vl-ctc-20261223/vision.safetensors":"Qwen/Qwen3-VL/vision.safetensors",
 "visper-source/visper_vsr_base.pth":"ViSpeR/visper_vsr_base.pth",
 "qwen-asr-vision/cmlr-native-20261223/upstream/benchmarks/CMLR/language_models/lm_zh/model.pth":"CMLR/language-model/model.pth",
 "qwen-asr-vision/cmlr-native-20261223/upstream/benchmarks/CMLR/models/CMLR_V_WER8.0/model.pth":"CMLR/visual/model.pth",
}
CACHE_EXT={".npz",".npy",".mp4",".wav",".flac",".avi",".mkv",".mov",".m4a",".webm",".pkl",".parquet"}
WEIGHTS={".pt",".pth",".safetensors",".ckpt",".onnx"}
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def exists(p):return p.exists() or p.is_symlink()
def link(src,dest):
    if exists(src):
        assert src.is_symlink() and src.resolve()==dest.resolve(), src
        return
    src.parent.mkdir(parents=True,exist_ok=True);src.symlink_to(os.path.relpath(dest,src.parent))
def classify(p):
    if any(x in (".venv",".git","deps","__pycache__") for x in p.parts):return None
    if p.suffix in CACHE_EXT:return "cache"
    if p.suffix in WEIGHTS:
        if p.stem.isdigit() or re.search(r"(^|[_-])(shard|features?|teacher|cache|logprobs|static|noisy|paired|train_\d+|val_\d+|fresh_val|audio_units)([_-]|$)",p.stem,re.I):return "cache"
        if any(re.search(r"(features?|teacher|cache|logprobs|audio_units)$",part,re.I) for part in p.parts[:-1]):return "cache"
        return "models"
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--dataset",type=pathlib.Path,required=True);ap.add_argument("--external",type=pathlib.Path,required=True);ap.add_argument("--preview",action="store_true");a=ap.parse_args()
    src=a.dataset.expanduser().absolute();ext=a.external.expanduser().absolute();data=ROOT/"data";logs=data/"logs/Chinese-LiPS";view=data/"workspace/Chinese-LiPS"
    assert src.is_dir() and src!=view and src!=logs
    moves=[]
    # First normalize official files at their public names.
    for rel in ["raw-face-20261225/val.zip","raw-face-20261225/official-test-audit-20261226/meta_test.csv",*(f"raw-train-20261227/train.z{i:02d}" for i in range(1,9))]:
        p=src/rel
        if p.is_file() and not p.is_symlink():
            dst=src/p.name
            if exists(dst):assert digest(dst)==digest(p),(p,dst)
            else:moves.append((p,dst,"official",None))
    # All non-official legacy top-level items form the historical run tree.
    for p in sorted(src.iterdir()):
        if p.name not in OFFICIAL:moves.append((p,logs/p.name,"legacy",None))
    # Preflight collision check before any rename.
    for p,dst,kind,_ in moves:
        if exists(dst):raise RuntimeError(f"destination already exists: {dst}")
    ext_plan=[]
    for rel,name in EXTERNAL.items():
        p=src/rel
        if p.exists() and not p.is_symlink():
            target=ext/name
            if exists(target):raise RuntimeError(f"external target exists: {target}")
            ext_plan.append((logs/rel,target,"external",rel))
    classifications=[]
    external_rels=[pathlib.PurePath(x) for x in EXTERNAL]
    for p in src.rglob("*"):
        if p.is_symlink() or not p.is_file():continue
        rel=p.relative_to(src)
        if rel.parts[0] in OFFICIAL or p.name in OFFICIAL or any(rel==x or x in rel.parents for x in external_rels):continue
        kind=classify(rel)
        if kind:
            target=data/kind/"Chinese-LiPS"/rel
            if exists(target):raise RuntimeError(f"artifact target exists: {target}")
            classifications.append((logs/rel,target,kind,str(rel)))
    # Coalesce pure cache directories into single renames/links; preserve mixed
    # directories and their JSON manifests/logs in the run tree.
    cache_rel={pathlib.Path(rel) for _,_,kind,rel in classifications if kind=="cache"}
    candidates=sorted({q.parent for q in cache_rel},key=lambda q:(len(q.parts),str(q)))
    packed=[]
    for rel in candidates:
        if not rel.parts or any(x==rel or x in rel.parents for x in packed):continue
        contents=list((src/rel).rglob("*"))
        if contents and all(not p.is_symlink() and (p.is_dir() or p.relative_to(src) in cache_rel) for p in contents):
            target=data/"cache/Chinese-LiPS"/rel
            if exists(target):raise RuntimeError(f"cache target exists: {target}")
            packed.append(rel)
    classifications=[step for step in classifications if not (step[2]=="cache" and any(x in pathlib.Path(step[3]).parents for x in packed))]
    classifications.extend((logs/rel,data/"cache/Chinese-LiPS"/rel,"cache",str(rel)) for rel in packed)
    counts=Counter(k for _,_,k,_ in moves+ext_plan+classifications)
    print(json.dumps({"source":str(src),"view":str(view),"counts":dict(counts),"external": [str(x[1]) for x in ext_plan]},ensure_ascii=False))
    if a.preview:return
    for p in (logs,view,ext,data/"models",data/"cache"):p.mkdir(parents=True,exist_ok=True)
    journal=data/"logs"/f"storage-migration-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with journal.open("x") as j:
        def move(p,dst,kind,rel):
            dst.parent.mkdir(parents=True,exist_ok=True)
            assert not exists(dst) and p.stat().st_dev==dst.parent.stat().st_dev,(p,dst)
            old=p.stat();p.rename(dst);new=dst.stat()
            assert (old.st_ino,old.st_size)==(new.st_ino,new.st_size)
            if kind in ("models","cache","external"):link(p,dst)
            j.write(json.dumps(dict(source=str(p),destination=str(dst),kind=kind,inode=new.st_ino,bytes=new.st_size),ensure_ascii=False)+"\n");j.flush()
            if kind!="cache":os.fsync(j.fileno())
        for step in moves:move(*step)
        for step in ext_plan:move(*step)
        for step in classifications:move(*step)
        for p,dst,k,_ in moves:
            if k=="official":
                rel=p.relative_to(src)
                link(logs/rel,dst)
        for p in src.iterdir():
            if p.name in OFFICIAL and p.name!=".DS_Store":link(view/p.name,p)
        for p in logs.iterdir():link(view/p.name,p)
        assert all(p.name in OFFICIAL for p in src.iterdir())
        for p,dst,k,_ in ext_plan+classifications:assert p.resolve()==dst.resolve() and dst.exists()
        os.fsync(j.fileno())
    print(json.dumps({"state":"complete","journal":str(journal),"counts":dict(counts),"official":sorted(p.name for p in src.iterdir())},ensure_ascii=False))
if __name__=="__main__":main()
