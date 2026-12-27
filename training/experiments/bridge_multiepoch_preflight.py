"""Exp59 fit-only nested coverage manifest audit, no inference or updates."""
import argparse, collections, csv, json, os, pathlib, random, hashlib
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.cer import normalize
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--run',type=pathlib.Path,required=True);a=p.parse_args()
    os.umask(0o077);assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(a.run,True)
    import torch
    import sys;sys.path.append(str(a.data/"qwen25vl-verify/.venv/lib/python3.11/site-packages"))
    from tokenizers import Tokenizer
    torch.set_num_threads(2)
    root=a.data/'qwen-asr-vision';old=root/'balanced-scale-8192-20261223';prior=root/'balanced-scale-2048-20261223';warm=root/'warm2a-logit-kd-20261223'
    split=root/'speaker-invariant-20261225/manifest.json';diag=a.run.parent/'domain-diagnostic-20261226/manifest.json'
    assert sha(split)=='d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85'
    assert sha(diag)=='796f0f2e427a26dd0d93249069b21a3f2ccb685da0f4dd71e808e99114b485ce'
    s=json.loads(split.read_text());fit=set(s['split_speakers']['fit']);assert len(fit)==145 and not fit&set(s['split_speakers']['dev']+s['split_speakers']['locked'])
    ex={t[k]['id'] for t in json.loads(diag.read_text())['triples'] for k in ('A','B')}
    src=[old/'initial_manifest.json', prior/'new_train.jsonl',old/'new_train.jsonl'];rows=[x for x in json.loads(src[0].read_text()) if x['split']=='train']
    for f in src[1:]:rows += [json.loads(l) for l in f.read_text().splitlines()]
    assert len(rows)==8224 and len({x['index'] for x in rows})==len(rows) and len({x['id'] for x in rows})==len(rows)
    meta=a.data/'meta_train.csv';assert sha(meta)==s['metadata_sha']['meta_train.csv']
    with meta.open() as f:refs={r['ID']:normalize(r['TEXT']) for r in csv.DictReader(f)}
    real=collections.defaultdict(list);still=[]
    for r in rows:
        base=r['id'].removesuffix('-still')
        if base.split('_')[0] not in fit or base in ex:continue
        assert r['split']=='train' and base in refs
        if r['condition']=='real':
            assert normalize(r['ref'])==refs[base] and refs[base]
            real[base.split('_')[0]].append(r)
        else:assert r['condition']=='still' and not r['ref'];still.append(r)
    assert sum(map(len,real.values()))==6706 and len(real)==144 and len(still)>=24
    rng=random.Random(590126);sp=sorted(real);rng.shuffle(sp)
    for v in real.values():rng.shuffle(v)
    picks=[]
    while len(picks)<6144:
        for u in sp:
            if real[u] and len(picks)<6144:picks.append(real[u].pop())
    rng.shuffle(still);chosen=picks+still[:24];assert len({x['id'] for x in chosen})==6168
    tokpath=root/'model/tokenizer.json';tok=Tokenizer.from_file(str(tokpath));eot=tok.token_to_id('<|im_end|>');assert isinstance(eot,int)
    out=[]
    for n,r in enumerate(chosen):
        if n%16==0:guard(a.run)
        i=r['index'];b,ff=(old,'features') if i>=2727 else (prior,'features') if i>=1191 else (warm,'enhanced_features')
        v=b/ff/f'{i:04d}.pt';d=torch.load(v,map_location='cpu',weights_only=True)
        assert d['index']==i and d['f'].shape==(1,d['frames'],768) and d['frames']>0 and torch.isfinite(d['f']).all()
        x=dict(row=r,feature=str(v.relative_to(root)),feature_sha=sha(v),frames=d['frames'],teacher=None,teacher_sha=None)
        if r['condition']=='real':
            t=b/'teacher'/f'{i:04d}.pt';q=torch.load(t,map_location='cpu',weights_only=True)
            ids=tok.encode(normalize(r['ref']),add_special_tokens=False).ids+[eot];assert q['id']==r['id'] and q['index']==i and q['ids'].tolist()==ids
            assert q['top'].shape==(len(ids),64) and q['p'].shape==(len(ids),65) and torch.isfinite(q['p']).all() and (q['p']>=0).all() and torch.allclose(q['p'].sum(-1),torch.ones(len(ids)),atol=1e-4)
            x.update(teacher=str(t.relative_to(root)),teacher_sha=sha(t))
        out.append(x)
        if (n+1)%128==0:print('AUDITED',n+1,len(chosen),flush=True)
    assert len({x['row']['id'].split('_')[0] for x in out[:3072]})==144
    obj=dict(state='verified',rows=out,split_manifest=sha(split),diagnostic_manifest=sha(diag),source_sha=[sha(f) for f in src],metadata_sha=sha(meta),tokenizer_sha=sha(tokpath),warm_sha=sha(old/'expanded_final.pt'),seed=590126,steps=12672,arms={'A':{'real':3072,'epochs':4,'static_repeats_per_epoch':4},'B':{'real':6144,'epochs':2,'static_repeats_per_epoch':8}},static=24,eligible=6706,speakers=144)
    dst=a.run/'train-manifest.json';s=json.dumps(obj,sort_keys=True,ensure_ascii=False)
    if dst.exists():assert dst.read_text()==s
    else:
        temp=dst.with_suffix('.tmp');temp.write_text(s);temp.replace(dst)
    print('VERIFIED',sha(dst),len(out),flush=True)
if __name__=='__main__':main()
