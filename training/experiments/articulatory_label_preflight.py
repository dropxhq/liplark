"""Prepare text-derived approximate Mandarin phone/viseme CTC label feasibility.

Unlike previous whole-syllable pinyin CTC, expand initials, vowels/glides and
codas. The mapping is an explicit pragmatic proxy (not ground-truth IPA,
not exact reproduction of the cascade-free paper). No audio, timestamps,
locked examples, new model, or train/val leakage.
"""
import argparse, collections, csv, hashlib, json, pathlib
from training.evaluation.cer import normalize
from training.evaluation.ctc_prefix_experiment import sha, atomic_json
from training.experiments.paired_visual_ctc import resource_snapshot,evaluate_guard
SOURCE="d5d399406ceb02eff4dda11c3f87427084b03d5b571d3f4ee37903d2d2193f85"
CACHE="c2f1164abfcc0f9e6c73bd94a0a6f835edea26f8d106889baddda7b8700f8afc"
INITIALS={"b":"p","p":"ph","m":"m","f":"f","d":"t","t":"th","n":"n","l":"l","g":"k","k":"kh","h":"x","j":"tc","q":"tch","x":"c","zh":"tsh","ch":"tshh","sh":"sh","r":"r","z":"ts","c":"tsh_asp","s":"s"}
FINALS={
 "a":"a","o":"o","e":"e","ai":"a j","ei":"e j","ao":"a w","ou":"o w",
 "an":"a n","en":"e n","ang":"a ng","eng":"e ng","er":"er",
 "i":"i","ia":"i a","ie":"i e","iao":"i a w","iou":"i o w","ian":"i e n","in":"i n","iang":"i a ng","ing":"i ng","iong":"i o ng",
 "u":"u","ua":"u a","uo":"u o","uai":"u a j","uei":"u e j","uan":"u a n","uen":"u e n","uang":"u a ng","ueng":"u e ng","ong":"u ng",
 "v":"y","ve":"y e","van":"y e n","vn":"y n"
}
VIS_GROUPS=(
 ("bilabial","p ph m"),("labiodental","f"),("dental","t th n l"),
 ("velar","k kh x ng"),("palatal","tc tch c"),("retroflex","tsh tshh sh r"),
 ("sibilant","ts tsh_asp s"),("open","a"),("mid","e o er"),
 ("front","i apical_retroflex apical_dental j"),("round","u w"),("front_round","y"),("unknown","UNK"))
VIS={p:v for v,ps in VIS_GROUPS for p in ps.split()}
assert set(INITIALS.values())<=set(VIS)
def labels(text):
    from pypinyin import lazy_pinyin,Style
    i=lazy_pinyin(text,style=Style.INITIALS,errors=lambda s:list(s))
    f=lazy_pinyin(text,style=Style.FINALS,errors=lambda s:list(s))
    assert len(i)==len(f)==len(text)
    p=[];unknown=0
    for c,a,b in zip(text,i,f):
        if b not in FINALS or a not in {*INITIALS,""} or c==b:
            p.append("UNK");unknown+=1;continue
        if a:p.append(INITIALS[a])
        if b=="i" and a in ("zh","ch","sh","r"):p.append("apical_retroflex")
        elif b=="i" and a in ("z","c","s"):p.append("apical_dental")
        else:p.extend(FINALS[b].split())
    return p,[VIS[q] for q in p],unknown
def minframes(seq):
    return len(seq)+sum(a==b for a,b in zip(seq,seq[1:]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args();a.run.mkdir(parents=True,exist_ok=True)
    root=a.data/"qwen-asr-vision";source=root/"speaker-invariant-20261225/manifest.json";cache=root/"projector-copy-20261225/cache-manifest.json";assert sha(source)==SOURCE and sha(cache)==CACHE
    m=json.loads(source.read_text());c=json.loads(cache.read_text());assert c["source_manifest"]==SOURCE
    assert sha(a.data/"meta_train.csv")==m["metadata_sha"]["meta_train.csv"]
    wanted={r["id"]:r for r in m["sets"]["fit_real"]+m["sets"]["dev_real"]}
    assert len(wanted)==2348
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={r["ID"]:normalize(r["TEXT"]) for r in csv.DictReader(f) if r["ID"] in wanted}
    assert set(texts)==set(wanted)
    import torch,pypinyin
    torch.set_num_threads(2);assert pypinyin.__version__=="0.55.0"
    out=[]
    for j,r in enumerate(c["rows"]):
        if r["condition"]!="real":continue
        if j%32==0:evaluate_guard(resource_snapshot(a.run))
        ident=r["id"];assert r["split"] in ("fit","dev") and ident in wanted and wanted[ident]["text_sha"]==hashlib.sha256(texts[ident].encode()).hexdigest()==r["text_sha"]
        # cache stores one numbered file per row, confirm the bound row
        path=cache.parent/"features"/f"{j:04d}.pt"
        d=torch.load(path,weights_only=True,map_location="cpu");assert d["row"]==r
        frames=d["f"].shape[1];assert d["f"].shape==(1,frames,768)
        phones,vis,unk=labels(texts[ident]);out.append(dict(id=ident,split=r["split"],speaker=r["speaker"],text_sha=r["text_sha"],chars=len(texts[ident]),phone=phones,viseme=vis,unknown=unk,frames=frames,min_phone_frames=minframes(phones),min_viseme_frames=minframes(vis)))
    assert len(out)==2348 and len({r["id"] for r in out})==2348
    fit=[r for r in out if r["split"]=="fit"];dev=[r for r in out if r["split"]=="dev"];assert len(fit)==2048 and len(dev)==300 and not {r["speaker"] for r in fit}&{r["speaker"] for r in dev}
    def stats(rows):
        return dict(clips=len(rows),speakers=len({r["speaker"] for r in rows}),chars=sum(r["chars"] for r in rows),unknown=sum(r["unknown"] for r in rows),phones=sum(len(r["phone"]) for r in rows),visemes=sum(len(r["viseme"]) for r in rows),phone_infeasible=sum(r["min_phone_frames"]>r["frames"] for r in rows),viseme_infeasible=sum(r["min_viseme_frames"]>r["frames"] for r in rows))
    vocab={k:["blank",*sorted({p for r in fit for p in r[k]}|{"UNK" if k=="phone" else "unknown"})] for k in ("phone","viseme")}
    oov={k:sum(p not in vocab[k] for r in dev for p in r[k]) for k in vocab}
    summary=dict(source_sha=SOURCE,cache_sha=CACHE,version=pypinyin.__version__,mapping="approximate tone-free articulatory proxy",fit=stats(fit),dev=stats(dev),vocab=vocab,dev_oov=oov)
    atomic_json(a.run/"label-manifest.json",dict(summary=summary,rows=out));atomic_json(a.run/"summary.json",summary);print(json.dumps(summary,ensure_ascii=False))
if __name__=="__main__":main()
