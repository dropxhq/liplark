import torch,pathlib,collections,json,csv,hashlib
from training.evaluation.cer import normalize
from training.datasets.select_raw_face_train_ranges import guard
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
torch.set_num_threads(2);d=pathlib.Path.home()/'workspace/datasets/Chinese-LiPS';root=d/'qwen-asr-vision';r=root/'audio-unit-ctc-20261226';guard(r,True)
m=json.loads((r/'unit-labels.json').read_text());c=torch.load(r/'codebook.pt',weights_only=True,map_location='cpu');assert c['manifest_sha']==sha(r/'unit-labels.json') and torch.isfinite(c['center']).all() and torch.isfinite(c['codebook']).all()
src=root/'speaker-invariant-20261225/manifest.json';s=json.loads(src.read_text())['split_speakers'];assert m['source_sha']==sha(src)
groups=collections.defaultdict(dict)
for x in m['rows']:
 assert x['speaker'] in s['fit'] and x['id'].split('_')[0]==x['speaker'];groups[x['shard']][x['id']]=x
count=0
with (d/'meta_train.csv').open(encoding='utf-8-sig',newline='') as f:texts={x['ID']:normalize(x['TEXT']) for x in csv.DictReader(f)}
for shard,rows in groups.items():
 guard(r);orig=torch.load(root/'align10k-20261222'/shard,map_location='cpu',weights_only=True)
 for x in orig:
  if x['id'] not in rows:continue
  y=rows[x['id']];v=x['a'][0].float()
  units=(torch.nn.functional.normalize(v-c['center'],dim=-1)@c['codebook'].T).argmax(1).unique_consecutive().add(1).tolist()
  assert units==y['units'] and 2<=len(units)<=y['frames']==x['f'].shape[1] and y['audio_steps']==len(v)
  assert normalize(x['text'])==texts[x['id']] and hashlib.sha256(texts[x['id']].encode()).hexdigest()==y['text_sha'];count+=1
assert count==512
base=json.loads((root/'visual-augmentation-20261226/manifest.json').read_text()); ids={x['id'] for x in m['rows']};still=[x for x in base['still'] if x['id'] not in ids]
for x in base['fit']:
 if len(still)==16:break
 if x['id'] not in ids|{v['id'] for v in still}:still.append(x)
assert len(still)==16 and all(x['speaker'] in s['fit'] for x in still)
m2={k:base[k] for k in ('dev','devstill','source_sha','start_sha','meta_sha','zip_mtime_ns','zip_size')};m2.update(fit=m['rows'],still=still,unit_manifest_sha=sha(r/'unit-labels.json'),codebook_sha=sha(r/'codebook.pt'))
assert len({x['id'] for k in ('fit','still','dev','devstill') for x in m2[k]})==860
(r/'manifest.json').write_text(json.dumps(m2,ensure_ascii=False));(r/'preflight-verified.json').write_text(json.dumps({'state':'verified','count':count,'manifest_sha':sha(r/'manifest.json'),'unit_manifest_sha':sha(r/'unit-labels.json'),'codebook_sha':sha(r/'codebook.pt')}));print('VERIFIED',count,sha(r/'manifest.json'))
