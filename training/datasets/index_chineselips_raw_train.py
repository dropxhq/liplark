"""Index fit FACE local ZIP records across verified split volumes; do not extract."""
import argparse
import collections
import csv
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import time
import zipfile
from training.datasets.download_chineselips_raw_train import REV,SIZE,DIGESTS
from training.datasets.select_raw_face_train_ranges import HEADER,NAME,META,SPLIT,sha,atomic

class SplitReader:
    def __init__(self,paths,volume_size):
        self.size=volume_size
        self.files=[p.open("rb") for p in paths]
        self.total=len(paths)*volume_size
        assert all(os.fstat(f.fileno()).st_size==volume_size for f in self.files)
    def read(self,offset,n):
        assert offset>=0 and n>=0 and offset+n<=self.total
        out=bytearray()
        while n:
            vol,pos=divmod(offset,self.size)
            count=min(n,self.size-pos)
            b=os.pread(self.files[vol].fileno(),count,pos)
            assert len(b)==count
            out.extend(b)
            offset+=count
            n-=count
        return bytes(out)
    def close(self):
        for f in self.files:f.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=pathlib.Path,required=True)
    a=p.parse_args()
    d=a.data
    r=d/"raw-train-20261227"
    os.umask(0o077)
    assert os.uname().sysname=="Linux" and os.getpriority(os.PRIO_PROCESS,0)>=15
    with (r/"index.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        v=json.loads((r/"status.json").read_text())["verified"]
        assert v and len(v)<=8
        for i,x in enumerate(v):
            assert x==dict(name=f"train.z{i+1:02d}",size=SIZE,sha256=DIGESTS[i])
        assert sha(d/"meta_train.csv")==META
        sp=d/"qwen-asr-vision/speaker-invariant-20261225/manifest.json"
        assert sha(sp)==SPLIT
        split=json.loads(sp.read_text())["split_speakers"]
        fit=set(split["fit"])
        assert len(fit)==145 and not fit & (set(split["dev"])|set(split["locked"]))
        with zipfile.ZipFile(d/"processed_train.zip") as z:
            processed={pathlib.PurePosixPath(v).stem for v in z.namelist() if v.startswith("processed_train/") and v.endswith(".mp4")}
        with (d/"meta_train.csv").open(encoding="utf-8-sig") as f:
            allowed={row["ID"]:dict(speaker=row["ID"].split("_")[0],text_sha=hashlib.sha256(row["TEXT"].encode()).hexdigest()) for row in csv.DictReader(f) if row["ID"].split("_")[0] in fit and row["ID"] in processed}
        assert allowed
        reader=SplitReader([r/x["name"] for x in v],SIZE)
        try:
            assert reader.read(0,4)==b"PK\x07\x08"
            manifest=r/"fit-face-local-index.json"
            if manifest.exists():
                state=json.loads(manifest.read_text())
                assert state["revision"]==REV and state["metadata_sha"]==META and state["split_sha"]==SPLIT
                assert state["verified_volumes"]==v[:len(state["verified_volumes"])]
            else:
                state=dict(revision=REV,metadata_sha=META,split_sha=SPLIT,next_offset=4,records_scanned=0,verified_volumes=[],samples=[])
            state["verified_volumes"]=v
            seen=set()
            for x in state["samples"]:
                assert x["id"] in allowed and x["id"] not in seen and allowed[x["id"]]["text_sha"]==x["text_sha"]
                seen.add(x["id"])
            def save(reason):
                counts=collections.Counter(x["speaker"] for x in state["samples"])
                state.update(reason=reason,fit_ids=len(allowed),indexed=len(seen),speakers=len(counts),counts=counts)
                atomic(manifest,state)
                atomic(r/"index-status.json",dict(state=reason,time=time.time(),records=state["records_scanned"],next_offset=state["next_offset"],fit_ids=len(allowed),indexed=len(seen),speakers=len(counts),verified_volumes=len(v)))
                print("INDEX",reason,state["records_scanned"],len(seen),len(counts),state["next_offset"],flush=True)
            while True:
                offset=state["next_offset"]
                if state["records_scanned"]%1000==0:
                    assert shutil.disk_usage(r).free>30*2**30
                    mem={k:int(vals.split()[0]) for line in pathlib.Path("/proc/meminfo").read_text().splitlines() if ":" in line for k,vals in [line.split(":",1)]}
                    assert mem["MemAvailable"]/mem["MemTotal"]>.25 and (mem["SwapTotal"]-mem["SwapFree"])/1024<=256
                    save("scanning")
                if offset+4>reader.total:
                    save("verified_prefix_end")
                    break
                signature=reader.read(offset,4)
                if signature==b"PK\x01\x02":
                    save("central_directory_seen")
                    break
                if signature!=b"PK\x03\x04":
                    save("unsupported_header")
                    raise RuntimeError(f"unexpected signature at virtual offset {offset}: {signature.hex()}")
                if offset+HEADER.size>reader.total:
                    save("verified_prefix_end")
                    break
                _,ver,flags,method,tm,dt,crc,cs,us,n,e=HEADER.unpack(reader.read(offset,HEADER.size))
                if flags&~0x800 or method not in (0,8) or not(0<n<=4096 and e<=65535) or cs==0xffffffff or us==0xffffffff:
                    save("unsupported_header")
                    raise RuntimeError(f"unsupported ZIP header at {offset}")
                begin=offset+HEADER.size+n+e
                end=begin+cs
                if end>reader.total:
                    save("verified_prefix_end")
                    break
                name=reader.read(offset+HEADER.size,n).decode("utf-8")
                m=NAME.fullmatch(name)
                if m and m[1]+"_"==m[2][:len(m[1])+1] and m[2] in allowed:
                    ident=m[2]
                    assert ident not in seen and cs>0 and us>0
                    row=dict(id=ident,**allowed[ident],header_offset=offset,payload_offset=begin,compressed_bytes=cs,bytes=us,crc32=f"{crc:08x}",method=method)
                    state["samples"].append(row)
                    seen.add(ident)
                # No payload read (including media from dev/locked speakers or PPT/audio).
                state["records_scanned"]+=1
                state["next_offset"]=end
        finally:reader.close()

if __name__=="__main__":main()
