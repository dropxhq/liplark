"""Resume verified public Chinese-LiPS train volumes for local research only.

Only downloads on explicitly selected Linux workstation. Does not access test
files, accept new terms, unpack or redistribute the data.
"""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,time,fcntl
REV="db96948538811029011eee44602438a26710ecd9"
SIZE=8589934592
DIGESTS=[
"591449b572dc30040c9967bbd419d5e318ee9725b9c2cd41d4e3e958fb5ebc04",
"b379d0202eae556eaec6b1a5baa228680d6134a7c2aa3dc84929b551ca30c959",
"bb808b52e0687da7ec4a0544c83879a9898f6fb79eb8f145cb4c68d90d352c9a",
"598cbc338ac1a8d89ccae9355d626110f733709bbc4e7bb4e7f8323f387bb28b",
"a06e3617ee61bac07d15fd632bbfee9c8b7c4f43ed63e198263bf966c8fceea3",
"6e4c9cd8e446c34be03d171b134cf39dd438ed1a68fde492d46053d8613cb11c",
"dcb7aa8fc9525aea1b3d97b867d669ee70b5e3bacefaf83b21abfc96d5049527",
"f5509751fc692bad2836bad7b21bd07a74fe42fd2647642ed23b386f025b7d2b"]
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,x):
 t=p.with_suffix(".tmp");t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);a=p.parse_args()
 assert os.uname().sysname=="Linux" and os.getpriority(os.PRIO_PROCESS,0)>=15
 os.umask(0o077);r=a.data/"raw-train-20261227";r.mkdir(exist_ok=True);verified=[]
 with (r/"download.lock").open("a") as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for n,h in enumerate(DIGESTS,1):
   name=f"train.z{n:02d}";dst=r/name;part=r/(name+".partial")
   if not dst.exists():
    left=SIZE-(part.stat().st_size if part.exists() else 0)
    assert left>=0 and shutil.disk_usage(r).free>left+30*2**30,"insufficient disk"
    write(r/"status.json",dict(state="downloading",volume=name,verified=verified,time=time.time()))
    if left:
     url=f"https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/{REV}/{name}"
     # Do not authenticate, accept license prompts, or download other paths.
     subprocess.run(["curl","--fail","--location","--retry","3","--retry-delay","10","--connect-timeout","20","--speed-limit","10240","--speed-time","120","--limit-rate","12M","--continue-at","-","--output",str(part),url],check=True)
    assert part.stat().st_size==SIZE and sha(part)==h,"size/hash mismatch; retain partial for diagnosis"
    part.replace(dst)
   assert dst.stat().st_size==SIZE and sha(dst)==h
   verified.append(dict(name=name,size=SIZE,sha256=h));write(r/"status.json",dict(state="verified_volume",volume=name,verified=verified,time=time.time()));print("VERIFIED",name,flush=True)
  write(r/"status.json",dict(state="complete_public_volumes",revision=REV,verified=verified,bytes=SIZE*len(DIGESTS),note="Official listing has eight split volumes; no final train.zip listed. Not a verified extractable complete archive; fit FACE local-header scan and coverage audit still required."))
if __name__=="__main__":main()
