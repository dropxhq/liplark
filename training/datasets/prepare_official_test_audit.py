"""Download only pre-registered test FACE clip ranges; never full archive or audio."""
import argparse,collections,csv,hashlib,io,json,pathlib,random,re,urllib.request,zipfile
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize
REV="db96948538811029011eee44602438a26710ecd9"
SIZE=8445567915
URL=f"https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/{REV}/test.zip"
META_SHA="f2ad37b496446043d5182dddaa3d4114a403292c154416f12be06b9f94cdf095"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
class RangeReader(io.RawIOBase):
 def __init__(self,r):self.pos=0;self.r=r;self.bytes=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,n,whence=0):
  q=(n if whence==0 else self.pos+n if whence==1 else SIZE+n);assert 0<=q<=SIZE;self.pos=q;return q
 def read(self,n=-1):
  if n<0:n=SIZE-self.pos
  n=min(n,SIZE-self.pos)
  if n==0:return b""
  assert n<=16*1024*1024
  guard(self.r); assert self.bytes+n<=512*1024*1024
  start=self.pos;end=start+n-1
  req=urllib.request.Request(URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
  with urllib.request.urlopen(req,timeout=25) as x:
   assert x.status==206 and x.headers.get("Content-Range")==f"bytes {start}-{end}/{SIZE}",(x.status,x.headers.get("Content-Range"))
   data=x.read(n+1);assert len(data)==n
  self.pos+=n;self.bytes+=n
  return data
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);p.add_argument("--manifest-only",action="store_true");a=p.parse_args();r=a.run
 guard(r,True);meta=r/"meta_test.csv";assert sha(meta)==META_SHA
 test=rows(meta);train=rows(a.data/"meta_train.csv");val=rows(a.data/"meta_valid.csv")
 sp=lambda x:x["ID"].split("_")[0]
 assert len(test)==3908 and len({sp(x) for x in test})==21
 assert not {sp(x) for x in test}&{sp(x) for x in train+val}
 by=collections.defaultdict(list)
 for x in test:by[sp(x)].append(x)
 chosen=[];rng=random.Random(472026)
 for s,rs in sorted(by.items()):
  rs=sorted(rs,key=lambda x:x["ID"])
  for x in rng.sample(rs,2):
   assert normalize(x["TEXT"])
   chosen.append(dict(id=x["ID"],speaker=s,face=x["FACE"],ref_sha=hashlib.sha256(normalize(x["TEXT"]).encode()).hexdigest()))
 # Audit use only, rest of test remains reserved; no labels sent to model.
 manifest=dict(revision=REV,meta_sha=META_SHA,train_meta_sha=sha(a.data/"meta_train.csv"),val_meta_sha=sha(a.data/"meta_valid.csv"),seed=472026,test_count=len(test),audit=chosen,reserved_count=len(test)-len(chosen),speaker_count=21)
 f=r/"audit-manifest.json";serialized=json.dumps(manifest,ensure_ascii=False,sort_keys=True)
 if f.exists():assert f.read_text()==serialized
 else:f.write_text(serialized)
 reader=RangeReader(r)
 with zipfile.ZipFile(reader) as z:
  faces={pathlib.PurePosixPath(x.filename).name:x for x in z.infolist() if x.filename.endswith("_FACE.mp4")}
  print("ARCHIVE",len(z.infolist()),"faces",len(faces),"manifest",sha(f),flush=True)
  assert all(pathlib.PurePosixPath(x["face"]).name in faces for x in chosen)
  if a.manifest_only:return
  out=r/"face-clips";out.mkdir(exist_ok=True);records=[]
  for x in chosen:
   guard(r);info=faces[pathlib.PurePosixPath(x["face"]).name];assert info.file_size<=16*1024*1024
   dst=out/(x["id"]+".mp4")
   if dst.exists():
    import zlib
    assert dst.stat().st_size==info.file_size and zlib.crc32(dst.read_bytes())&0xffffffff==info.CRC
   else:
    data=z.read(info);assert len(data)==info.file_size;tmp=dst.with_suffix(".tmp");tmp.write_bytes(data);tmp.replace(dst)
   records.append(dict(id=x["id"],source_member=info.filename,bytes=info.file_size,crc=info.CRC,sha256=sha(dst)))
   print("FETCH",len(records),x["id"],info.file_size,"range_bytes",reader.bytes,flush=True)
  (r/"download-verified.json").write_text(json.dumps(dict(manifest_sha=sha(f),records=records,range_bytes=reader.bytes),indent=2));print("COMPLETE",flush=True)
if __name__=="__main__":main()
