"""Exp52 bounded stratified selective extraction of fit-only FACE members from split Chinese-LiPS ZIP.

Each range is strictly 206 and exact length. We never extract PPT/WAV, dev or
locked files. Local headers are validated against both metadata and processed
train ZIP member IDs. Candidate payload must be fully contained in a window.
"""
import argparse,collections,csv,hashlib,json,os,pathlib,random,re,shutil,struct,subprocess,time,urllib.request,zipfile,zlib
REV="db96948538811029011eee44602438a26710ecd9"
META="bc0150e082657698019a976b3a280c23f0640df38603f658870f548fe4268bac"
SPLIT="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
SIZE=8*2**30; WINDOW=8*2**20; SEED=520026
HEADER=struct.Struct("<4s5H3I2H")
NAME=re.compile(r"train/([0-9]{3}_[^/]+)/FACE/([0-9]{3}_[^/]+)_FACE\.mp4$")
def sha(p): return hashlib.file_digest(p.open("rb"),"sha256").hexdigest()
def atomic(p,obj):
    t=p.with_suffix(".tmp"); t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)); t.replace(p)
def guard(run,start=False):
    def out(*cmd): return subprocess.check_output(cmd,text=True,timeout=10)
    free=int(re.search(r"System-wide memory free percentage: (\d+)%",out("memory_pressure")).group(1))
    swap=float(re.search(r"used = ([\d.]+)M",out("sysctl","vm.swapusage")).group(1))
    disk=shutil.disk_usage(run).free/2**30; power=out("pmset","-g","batt"); therm=out("pmset","-g","therm")
    if free<(35 if start else 25) or swap>256 or disk<=20 or "AC Power" not in power or "No thermal warning" not in therm or "No performance warning" not in therm:
        raise RuntimeError(f"resource guard stopped: free={free} swap={swap} disk={disk:.2f}")
    return dict(free=free,swap=swap,disk=disk)
def download(volume,start,run):
    end=start+WINDOW-1
    url=f"https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/{REV}/train.z{volume:02d}"
    q=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
    with urllib.request.urlopen(q,timeout=20) as f:
        if f.status!=206 or f.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
            raise ValueError("server failed exact HTTP range")
        data=bytearray()
        while len(data)<WINDOW:
            guard(run); b=f.read(min(1024**2,WINDOW-len(data)))
            if not b: break
            data.extend(b)
        if len(data)!=WINDOW: raise ValueError("short range response")
        return bytes(data)
def candidates(buf,allowed):
    p=0
    while True:
        pos=buf.find(b"PK\x03\x04",p)
        if pos<0 or pos+HEADER.size>len(buf): return
        p=pos+4
        _,ver,flags,method,tm,dt,crc,csize,usize,n,e=HEADER.unpack_from(buf,pos)
        if flags&~0x800 or method not in (0,8) or not (0<n<=160 and e<=4096):continue
        begin=pos+HEADER.size+n+e
        if begin>len(buf):continue
        try:name=buf[pos+HEADER.size:pos+HEADER.size+n].decode("utf-8")
        except UnicodeDecodeError:continue
        m=NAME.fullmatch(name)
        if not m:continue
        dirname,ident=m.groups()
        if not ident.startswith(dirname+"_") or ident not in allowed:continue
        if not (0<csize<=WINDOW and 0<usize<=32*2**20 and begin+csize<=len(buf)):continue
        yield pos,begin,csize,usize,crc,method,name,ident
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--max-windows",type=int,default=512);p.add_argument("--speakers",type=int,default=100);p.add_argument("--per-speaker",type=int,default=16);a=p.parse_args()
    assert 1<=a.max_windows<=512 and 80<=a.speakers<=145 and 1<=a.per_speaker<=16
    os.umask(0o077); assert os.getpriority(os.PRIO_PROCESS,0)>=15
    run=a.run;run.mkdir(exist_ok=True,parents=True); (run/"face").mkdir(exist_ok=True)
    guard(run,True)
    sp=a.data/"qwen-asr-vision/speaker-invariant-20261225/manifest.json"; assert sha(sp)==SPLIT
    assert sha(a.data/"meta_train.csv")==META
    split=json.loads(sp.read_text())["split_speakers"];fit=set(split["fit"]); assert len(fit)==145 and not fit & (set(split["dev"])|set(split["locked"]))
    with zipfile.ZipFile(a.data/"processed_train.zip") as z:
        processed={pathlib.PurePosixPath(v).stem for v in z.namelist() if v.startswith("processed_train/") and v.endswith(".mp4")}
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig") as f:
        # Only use fit metadata. Do not retain actual transcript text in result.
        allowed={r["ID"]:dict(speaker=r["ID"].split("_")[0],text_sha=hashlib.sha256(r["TEXT"].encode()).hexdigest()) for r in csv.DictReader(f) if r["ID"].split("_")[0] in fit and r["ID"] in processed}
    previous=run.parent/"range-fit-20261225/manifest.json"
    if previous.exists():
        old=json.loads(previous.read_text());assert old["revision"]==REV and old["source_manifest"]==SPLIT
        for v in old["samples"]:allowed.pop(v["id"],None)
    assert allowed
    rng=random.Random(SEED)
    # Cover all volumes, evenly spaced strata; deterministic jitter except first stratum.
    windows=[]
    for stratum in range(64):
        volumes=list(range(1,9));rng.shuffle(volumes)
        for v in volumes:
            base=stratum*128*2**20
            offset=rng.randrange(0,128*2**20,WINDOW)
            windows.append([v,base+offset])
    manifest=run/"manifest.json"
    if manifest.exists():
        state=json.loads(manifest.read_text());assert state["revision"]==REV and state["source_manifest"]==SPLIT and state["window_bytes"]==WINDOW and state["config"]==[a.max_windows,a.speakers,a.per_speaker]
    else:
        state=dict(revision=REV,source_manifest=SPLIT,metadata_sha=META,window_bytes=WINDOW,config=[a.max_windows,a.speakers,a.per_speaker],seed=SEED,windows=windows,checked=[],samples=[],rejected=[])
    counts=collections.Counter()
    seen=set()
    for item in state["samples"]:
        path=run/"face"/(item["id"]+".mp4");assert item["id"] in allowed and item["id"] not in seen and sha(path)==item["sha256"];seen.add(item["id"]);counts[item["speaker"]]+=1
    def status(kind,**kw): atomic(run/"status.json",dict(state=kind,time=time.time(),checked=len(state["checked"]),clips=len(state["samples"]),speakers=len(counts),full_speakers=sum(n>=a.per_speaker for n in counts.values()),guard=guard(run),**kw))
    def probe(path):
        cmd=["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate,nb_frames,duration","-of","json",str(path)]
        s=json.loads(subprocess.check_output(cmd,timeout=15))["streams"];assert len(s)==1
        v=s[0];assert (v["width"],v["height"])==(1280,720) and v["r_frame_rate"]=="30/1" and 10<=int(v["nb_frames"])<=750
        return v
    for v,start in windows[:a.max_windows]:
        if len(state["samples"])>=1500 and len(counts)>=a.speakers:break
        if [v,start] in state["checked"]: continue
        status("fetching",volume=v,offset=start)
        try:buf=download(v,start,run)
        except (OSError,ValueError) as err:
            state["rejected"].append(dict(volume=v,start=start,reason=type(err).__name__))
            state["checked"].append([v,start]);atomic(manifest,state);continue
        for pos,begin,cs,us,crc,method,name,ident in candidates(buf,allowed):
            if ident in seen:continue
            speaker=allowed[ident]["speaker"]
            if counts[speaker]>=a.per_speaker :continue
            guard(run)
            try:
                raw=buf[begin:begin+cs] if method==0 else zlib.decompress(buf[begin:begin+cs],-15)
                assert len(raw)==us and zlib.crc32(raw)&0xffffffff==crc
                path=run/"face"/(ident+".mp4")
                tmp=path.with_suffix(".part.mp4");tmp.write_bytes(raw)
                try:video=probe(tmp)
                except Exception:
                    tmp.unlink(missing_ok=True);raise
                tmp.replace(path)
                record=dict(id=ident,speaker=speaker,text_sha=allowed[ident]["text_sha"],volume=v,offset=start+pos,compressed_bytes=cs,bytes=us,crc32=f"{crc:08x}",sha256=hashlib.sha256(raw).hexdigest(),video=video)
                state["samples"].append(record);seen.add(ident);counts[speaker]+=1;atomic(manifest,state)
            except (AssertionError,ValueError,zlib.error,KeyError,subprocess.SubprocessError,IndexError) as err:
                state["rejected"].append(dict(id=ident,reason=type(err).__name__))
        state["checked"].append([v,start]);atomic(manifest,state)
        status("scanning");print("SCAN",len(state["checked"]),len(state["samples"]),len(counts),sum(n>=a.per_speaker for n in counts.values()),flush=True)
    status("complete",network_budget_bytes=a.max_windows*WINDOW); print(json.dumps(dict(clips=len(state["samples"]),speakers=len(counts),full_speakers=sum(n>=a.per_speaker for n in counts.values()),counts=counts,checked=len(state["checked"])),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
