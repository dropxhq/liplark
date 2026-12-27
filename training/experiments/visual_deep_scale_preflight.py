"""Bounded local ZIP+metadata audit for the registered Exp60 large paired visual study."""
import argparse,collections,csv,fcntl,hashlib,json,os,pathlib,tempfile,zipfile
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
    tmp.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--run',type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    lock=(a.run/'preflight.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import cv2
    cv2.setNumThreads(1)
    d=a.data;r=a.run;inv=r/'candidate-inventory.json';h=sha(inv);assert h=='1b0243ef5c1779860f8d0ffd3c0efba5a4f69d3a72f75a88571368484949cf2e'
    m=json.loads(inv.read_text());assert m['state']=='candidate_inventory_not_decoded' and len(m['rows'])==25197 and m['target']==20480
    met=d/'meta_train.csv';zp=d/'processed_train.zip';assert sha(met)==m['metadata_sha'] and (zp.stat().st_size,zp.stat().st_mtime_ns)==(m['zip_size'],m['zip_mtime_ns'])
    sp=d/'qwen-asr-vision/speaker-invariant-20261225/manifest.json';assert sha(sp)==m['split_sha']
    split=json.loads(sp.read_text())['split_speakers'];people=set(split['fit']);assert len(people)==145 and not (people&set(split['dev']) or people&set(split['locked']))
    diag=d/'raw-face-20261225/domain-diagnostic-20261226/manifest.json';assert sha(diag)==m['diag_sha']
    prev=d/'qwen-asr-vision/visual-long-scale-20261226/manifest.json';assert sha(prev)==m['previous_manifest_sha']
    static=json.loads(prev.read_text())['still'];exclude={x['id'] for x in static}|{t[k]['id'] for t in json.loads(diag.read_text())['triples'] for k in ('A','B')}
    assert exclude==set(m['excluded_ids']) and len(static)==32
    with met.open(encoding='utf-8-sig') as f:texts={x['ID']:normalize(x['TEXT']) for x in csv.DictReader(f)}
    chars=set(s.split()[0] for s in (d/'cnvsrc2025-source/VSR/datamodule/char_units.txt').read_text().splitlines() if s.strip())
    assert all(x['speaker'] in people and x['id'].split('_')[0]==x['speaker'] and x['id'] not in exclude for x in m['rows'])
    partial=r/'preflight-partial.json'; rows=[];reject=collections.Counter();start=0
    if partial.exists():
        s=json.loads(partial.read_text());assert s['inventory_sha']==h;rows=s['rows'];reject.update(s['reject']);start=s['next']
    atomic(r/'status.json',dict(state='running',stage='preflight',accepted=len(rows),next=start))
    with zipfile.ZipFile(zp) as z,tempfile.TemporaryDirectory(dir=r) as tmp:
        v=pathlib.Path(tmp)/'v.mp4'
        for i,q in enumerate(m['rows'][start:],start):
            if len(rows)==m['target']:break
            if i%64==0:guard(r)
            label=texts[q['id']];assert len(label)==q['chars'] and hashlib.sha256(label.encode()).hexdigest()==q['text_sha']
            member=f"processed_train/{q['id']}.mp4";info=z.getinfo(member);assert info.CRC==q['crc'] and info.file_size==q['video_bytes']
            try:raw=z.read(info)
            except (zipfile.BadZipFile,ValueError):reject['crc']+=1;continue
            v.write_bytes(raw);cap=cv2.VideoCapture(str(v))
            try:
                f=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));hh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));ok,frame=cap.read()
            finally:cap.release()
            labels=[c if c in chars else '<unk>' for c in label]
            if not (ok and frame is not None and frame.shape[:2]==(96,96) and 24.5<=fps<=25.5 and w==hh==96 and f<=750 and f>=len(labels)+sum(x==y for x,y in zip(labels,labels[1:]))):
                reject['format_or_ctc']+=1
            else:rows.append(dict(q,frames=f,video_sha=hashlib.sha256(raw).hexdigest()))
            if (i+1)%256==0:
                atomic(partial,dict(inventory_sha=h,rows=rows,reject=dict(reject),next=i+1));atomic(r/'status.json',dict(state='running',stage='preflight',accepted=len(rows),next=i+1))
                print('PREFLIGHT',len(rows),i+1,dict(reject),flush=True)
    assert len(rows)==m['target'] and len({x['id'] for x in rows})==len(rows) and {x['speaker'] for x in rows}==people
    fsum=sum(x['frames'] for x in rows)
    atomic(r/'fit-manifest.json',dict(state='header_and_crc_audited',inventory_sha=h,rows=rows,static=static,reject=dict(reject),frames=fsum,estimated_fp16_768_feature_bytes=fsum*768*2))
    atomic(r/'status.json',dict(state='complete',stage='preflight',accepted=len(rows),frames=fsum,manifest_sha=sha(r/'fit-manifest.json')))
    print('PREFLIGHT COMPLETE',len(rows),fsum,dict(reject),flush=True)
if __name__=='__main__':main()
