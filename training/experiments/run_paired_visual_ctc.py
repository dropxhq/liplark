"""Guarded serial pipeline; run again with the same paths after an interruption."""
import argparse, fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path
from paired_visual_ctc import guard,resource_snapshot,evaluate_guard
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--run',required=True,type=Path);p.add_argument('--historical-swap',action='store_true',help='allow quiescent historical swap with a fixed new-swapout budget');a=p.parse_args()
run=a.run.resolve();run.mkdir(exist_ok=True,parents=True);os.umask(0o077)
lock=(run/'pipeline.lock').open('a+')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('Another instance owns the P1 serial pipeline')
if os.getpriority(os.PRIO_PROCESS,0)<15:os.setpriority(os.PRIO_PROCESS,0,15)
# Establish a single baseline for this whole queue, not one per model or phase.
os.environ.pop('LIPLARK_P1_SWAP_BASELINE',None)
if a.historical_swap:
    first=resource_snapshot(run)
    time.sleep(10)
    now=resource_snapshot(run)
    if not (first['free_pct']>=35 and now['free_pct']>=35 and first['swap_mib']<=3072 and now['swap_mib']<=3072 and now['swapout_mib']==first['swapout_mib'] and now['swap_mib']<=first['swap_mib']+8):
        raise SystemExit(f'Historical swap preflight failed: {first}, {now}')
    # Recover the original allowance after an interrupted executor, never rebase
    # on the higher swap amount left by the previous attempt.
    import re
    boot=int(re.search(r'sec = (\d+)',subprocess.check_output(['/usr/sbin/sysctl','kern.boottime'],text=True)).group(1))
    record=run/'swap-baseline.json'
    if record.exists():
        saved=json.loads(record.read_text())
        if saved['boot']!=boot:raise SystemExit('Boot changed: use ordinary guard after resource recovery')
        baseline=tuple(saved['baseline'])
    else:
        prior=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
        pg=prior.get('guard',{})
        if 'swap_baseline_mib' in pg:
            if prior['timestamp']<boot:raise SystemExit('Boot changed: baseline unavailable')
            baseline=(pg['swap_baseline_mib'],pg['swapout_mib']-pg['new_swapout_mib'])
        elif prior.get('state')=='running':
            raise SystemExit('Existing queue has no recoverable baseline')
        else:
            baseline=(now['swap_mib'],now['swapout_mib'])
        evaluate_guard(now,baseline)
        tmp=record.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(boot=boot,baseline=baseline)));tmp.replace(record)
    evaluate_guard(now,baseline)
    os.environ['LIPLARK_P1_SWAP_BASELINE']=json.dumps(baseline)
    print('DYNAMIC SWAP BASELINE',baseline,flush=True)
en=os.environ.copy();en.update(PYTORCH_ENABLE_MPS_FALLBACK='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1')
script=Path(__file__).resolve().with_name('paired_visual_ctc.py')
common=[sys.executable,'-u',str(script),'--data',str(a.data.resolve()),'--run',str(run)]
def state(s,**kw):
    d=dict(state=s,pid=os.getpid(),timestamp=time.time(),**kw)
    (run/'status.tmp').write_text(json.dumps(d));(run/'status.tmp').replace(run/'status.json')
    print(json.dumps(d),flush=True)
def job(phase,arm='head',stage=1):
    tag=f'{phase}-{arm}-s{stage}';mark=run/(tag+'.ok')
    if mark.is_file():return
    state('running',job=tag,guard=guard(run))
    with (run/(tag+'.log')).open('a') as f:
        child=subprocess.Popen(common+['--phase',phase,'--arm',arm,'--stage',str(stage)],env=en,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
        def halt(signum,_):child.terminate();child.wait();raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,halt)
        try:
            while child.poll() is None:
                try:rc=child.wait(timeout=5)
                except subprocess.TimeoutExpired:guard(run)
            rc=child.returncode
        except (Exception,KeyboardInterrupt):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
    if rc:raise RuntimeError(f'{tag} exited {rc}; see {tag}.log')
    mark.write_text(str(time.time()))
try:
    job('prepare')
    for st in (1,2):
        for arm in ('head','last2'):job('smoke',arm,st)
    for arm in ('head','last2'):job('train',arm,1)
    for arm in ('head','last2'):job('cache',arm,2)
    for arm in ('head','last2'):job('train',arm,2)
    for arm in ('head','last2'):job('eval',arm,2)
    result={}
    for arm in ('head','last2'):
        rows=[json.loads(s) for s in (run/f'{arm}-eval.jsonl').read_text().splitlines()]
        assert len(rows)==647
        cond={}
        for key in ('real','shuffled','still'):
            v=[r for r in rows if r['condition']==key];n=sum(r['n'] for r in v)
            cond[key]=dict(count=len(v),characters=n,cer=100*sum(r['edits'] for r in v)/n if n else None,ctc_cer=100*sum(r['ctc_edits'] for r in v)/n if n else None,nonempty=sum(bool(r['pred']) for r in v),truncated=sum(r['truncated'] for r in v),exact=sum(not r['edits'] for r in v))
        result[arm]=cond
    (run/'summary.json').write_text(json.dumps(result,indent=2));state('complete',results=result)
except (Exception,KeyboardInterrupt) as e:
    state('paused',reason=str(e));sys.exit(1)
