"""Paired zero-shot full-face vs mouth-only diagnostic; not a trained LipLark result."""
import argparse, collections, json, os, pathlib, re, shutil, statistics, subprocess, tempfile, time, unicodedata, zipfile

def clean(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s) if not(c.isspace() or unicodedata.category(c).startswith('P')))
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]
def guard(start=False):
    def out(*cmd): return subprocess.check_output(cmd,text=True,timeout=10)
    free=int(re.search(r'System-wide memory free percentage: (\d+)%',out('memory_pressure')).group(1))
    swap=float(re.search(r'used = ([\d.]+)M',out('sysctl','vm.swapusage')).group(1))
    if free < (35 if start else 25) or swap>256 or shutil.disk_usage(pathlib.Path.home()).free<20*2**30 or 'AC Power' not in out('pmset','-g','batt') or 'No thermal warning' not in out('pmset','-g','therm') or 'No performance warning' not in out('pmset','-g','therm'):
        raise RuntimeError(f'resource guard: free={free},swap={swap}')
    return free,swap
def prepare(data,run):
    old=data/'qwen25vl-verify'
    source=json.loads((data/'raw-face-20261225'/'face-val-manifest.json').read_text())
    rows=[]; speakers=set()
    for r in map(json.loads,(old/'clips.jsonl').read_text().splitlines()):
        if r['negative']: continue
        speaker=r['id'].split('_')[0]
        if speaker in speakers: continue
        speakers.add(speaker); rows.append({**r,'speaker':speaker,'mouth':r['path']})
    assert len(rows)==11
    clips=run/'clips'; clips.mkdir(exist_ok=True)
    ffmpeg=shutil.which('ffmpeg'); ffprobe=shutil.which('ffprobe')
    with zipfile.ZipFile(data/'raw-face-20261225'/'val.zip') as z, tempfile.TemporaryDirectory(dir=run) as td:
        for r in rows:
            guard(); src=pathlib.Path(td)/'raw.mp4'; src.write_bytes(z.read(source['members'][r['id']]))
            dst=clips/(r['id']+'.mp4')
            subprocess.run([ffmpeg,'-loglevel','error','-nostdin','-y','-threads','2','-i',str(src),'-map','0:v:0','-an','-vf','fps=25,scale=336:-2,format=gray','-c:v','libx264','-crf','18','-threads','2',str(dst)],check=True)
            assert subprocess.check_output([ffprobe,'-v','error','-show_entries','stream=codec_type','-of','csv=p=0',str(dst)],text=True).strip()=='video'
            r['face']=str(dst)
    for idx,r in enumerate(rows[:3]):
        item={'id':f'static-{idx+1}','reference':'','negative':True,'speaker':r['speaker']}
        for arm in ('mouth','face'):
            dst=clips/f'static-{idx+1}-{arm}.mp4'
            subprocess.run([ffmpeg,'-loglevel','error','-nostdin','-y','-threads','2','-i',r[arm],'-map','0:v:0','-an','-vf','select=eq(n\\,0),tpad=stop_mode=clone:stop_duration=3','-t','3','-c:v','libx264','-crf','18','-threads','2',str(dst)],check=True)
            item[arm]=str(dst)
        rows.append(item)
    (run/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--run',type=pathlib.Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    guard(True)
    if a.resume:
        rows=json.loads((a.run/'manifest.json').read_text())
        assert len(rows)==14
    else:
        a.run.mkdir(parents=True,exist_ok=False); rows=prepare(a.data,a.run)
    # Explicit still-image loop guarantees 75 frames (select+tpad on one-frame input can stop early).
    with tempfile.TemporaryDirectory(dir=a.run) as td:
        still=pathlib.Path(td)/'first.png'
        for idx,r in enumerate(rows[-3:]):
            assert r['negative']
            for arm in ('mouth','face'):
                dst=r[arm]; src=rows[idx][arm]
                subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y','-i',src,'-frames:v','1','-threads','2',str(still)],check=True)
                subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y','-loop','1','-framerate','25','-i',str(still),'-an','-frames:v','75','-c:v','libx264','-crf','18','-threads','2',dst],check=True)
                n=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',dst],text=True).strip()
                assert n=='75',n
    from mlx_vlm import generate,load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    import mlx.core as mx
    assert mx.metal.is_available() and 'gpu' in str(mx.default_device()).lower()
    model_path=a.data/'qwen25vl-verify'/'model'; assert (model_path/'model.safetensors').stat().st_size==3073720461
    model,processor=load(str(model_path),trust_remote_code=False); cfg=load_config(str(model_path))
    prompt='只根据这段无声视频中的嘴唇运动，逐字转写说话者说出的普通话，使用简体中文。不要描述画面，不要解释或补写。没有说话或完全看不清时只输出[空]。'
    existing=a.run/'results.jsonl'
    results=list(map(json.loads,existing.read_text().splitlines())) if a.resume and existing.exists() else []
    done={(r['id'],r['arm']) for r in results}; assert len(done)==len(results)
    assert done <= {(r['id'],arm) for r in rows for arm in ('mouth','face')}
    for r in rows:
        for arm in ('mouth','face'):
            if (r['id'],arm) in done: continue
            free,swap=guard(); start=time.monotonic(); path=r[arm]
            formatted=apply_chat_template(processor,cfg,prompt,video=path,fps=12.5)
            assert any(x in str(formatted) for x in ('<|video_pad|>','<video>'))
            y=generate(model,processor,formatted,video=path,fps=12.5,max_tokens=96,temperature=0.0,verbose=False); mx.synchronize()
            raw=y.text.strip(); pred='' if raw in ('[空]','【空】','空','') else clean(raw); target=clean(r['reference'])
            rec=dict(id=r['id'],arm=arm,negative=r['negative'],reference=r['reference'],text=raw,chars=len(target),edits=distance(target,pred),empty=not pred,seconds=time.monotonic()-start,prompt_tokens=getattr(y,'prompt_tokens',None),peak_gb=getattr(y,'peak_memory',None),free=free,swap=swap)
            with (a.run/'results.jsonl').open('a') as f: print(json.dumps(rec,ensure_ascii=False),file=f,flush=True)
            results.append(rec); print(r['id'],arm,rec['edits'],rec['chars'],rec['empty'],round(rec['seconds'],2),flush=True)
    summary={}
    for arm in ('mouth','face'):
        pos=[r for r in results if r['arm']==arm and not r['negative']]; neg=[r for r in results if r['arm']==arm and r['negative']]
        assert len(pos)==11 and len(neg)==3
        summary[arm]=dict(cer=100*sum(r['edits'] for r in pos)/sum(r['chars'] for r in pos),chars=sum(r['chars'] for r in pos),edits=sum(r['edits'] for r in pos),empty=sum(r['empty'] for r in pos),exact=sum(r['edits']==0 for r in pos),static_false=sum(not r['empty'] for r in neg),median_s=statistics.median(r['seconds'] for r in pos))
    (a.run/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
