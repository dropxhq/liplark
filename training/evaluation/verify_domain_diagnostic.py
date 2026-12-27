"""Independently verify sample membership and exact reference counts, paired diagnostics."""
import argparse,collections,csv,hashlib,json,os,pathlib,statistics
import numpy as np
from training.datasets.select_raw_face_train_ranges import guard
from training.evaluation.cer import normalize,edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import differences
from training.evaluation.domain_diagnostic_features import MANIFEST
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    r=a.run;assert os.getpriority(os.PRIO_PROCESS,0)>=15;guard(r,True);assert json.loads((r/"status.json").read_text())["state"]=="complete"
    mf=r/"manifest.json";assert sha(mf)==MANIFEST;m=json.loads(mf.read_text());root=a.data/"qwen-asr-vision";p=root/"historical-projector-20261225/train-manifest.json";assert sha(p)==m["bridge_training_sha"];seen={x["row"]["id"] for x in json.loads(p.read_text())["rows"] if x["row"]["condition"]=="real"};assert len(seen)==2048
    ref=root/"ctc-prefix-fusion-20261224/manifest.json";assert sha(ref)==m["reference_sha"];refs={x["index"]:x["ref"] for x in json.loads(ref.read_text())["rows"]}
    pool=r.parent/"scale-recrop-ctc-20261226/manifest.json";assert sha(pool)==m["source_sha"];pman=json.loads(pool.read_text());fit={x["id"]:x for x in pman["train"] if x["condition"]=="real"};dev={x["id"]:x for x in pman["dev"] if x["condition"]=="real"}
    expected={f'{tr["pair"]:03d}-{arm}':(tr,arm) for tr in m["triples"] for arm in "ABC"};files={p.stem:p for p in (r/"results").glob("*.json")};assert set(files)==set(expected) and len(expected)==165
    wanted={tr[k]["id"] for tr in m["triples"] for k in "AB"};assert len(wanted)==110 and wanted<=set(fit)
    with (a.data/"meta_train.csv").open(encoding="utf-8-sig",newline="") as f:texts={x["ID"]:normalize(x["TEXT"]) for x in csv.DictReader(f) if x["ID"] in wanted}
    assert set(texts)==wanted
    origin=r.parent/"crop-parity-fixed647-20261225";fm=origin/"recrop-feature-manifest.json";assert sha(fm)==m["feature_sha"];fr={x["index"]:x for x in json.loads(fm.read_text())["rows"]}
    rows={k:[] for k in "ABC"};spC=set();spA=set()
    for tr in m["triples"]:
        assert tr["A"]["id"] in seen and tr["B"]["id"] not in seen and tr["A"]["speaker"]==tr["B"]["speaker"] and tr["A"]["speaker"] not in spA;spA.add(tr["A"]["speaker"])
        assert tr["C"]["id"] in dev and tr["C"]["speaker"] not in {x["speaker"] for x in fit.values()}
        for a1,b1 in [("A","B"),("A","C"),("B","C")]:
            assert all(.75<=tr[b1][k]/tr[a1][k]<=1.25 for k in ("frames","ref_chars"))
    for stem,(tr,arm) in expected.items():
        x=tr[arm];o=json.loads(files[stem].read_text());assert o["manifest_sha"]==MANIFEST and o["id"]==x["id"] and o["arm"]==arm and o["pair"]==tr["pair"] and o["speaker"]==x["speaker"]
        t=texts[x["id"]] if arm!="C" else refs[x["index"]];assert hashlib.sha256(t.encode()).hexdigest()==x["ref_sha"]==o["ref_sha"] and len(t)==x["ref_chars"]==o["ref_chars"]
        assert o["ctc_edits"]==edit_distance(t,o["ctc_pred"]) and o["output"]["edits"]==edit_distance(t,o["output"]["pred"])
        if arm!="C":
            fp=r/"features"/(stem+".pt");meta=json.loads((r/"features"/(stem+".json")).read_text());assert sha(fp)==meta["feature_sha"]==o["feature_sha"] and meta["source_sha"]==x["npz_sha"] and sha(r.parent/"scale-fit-recrops-20261226"/(x["id"]+".npz"))==x["npz_sha"] and meta["ctc_pred"]==o["ctc_pred"]
        else:
            bp=origin/"qwen-recrop-results"/f'{x["index"]:04d}.json';bo=json.loads(bp.read_text());assert sha(bp)==o["baseline_sha"] and not differences(o["output"],bo["output"]) and fr[x["index"]]["ctc_pred"]==o["ctc_pred"] and bo["feature_sha"]==o["feature_sha"]==x["feature_sha"]
            if o["replayed"]:spC.add(x["speaker"])
        rows[arm].append(o)
    assert len(spC)==11 and len(spA)==55 and all(len(v)==55 for v in rows.values())
    scores={}
    for k,rs in rows.items():
        n=sum(x["ref_chars"] for x in rs)
        for mode in ("ctc","qwen"):
            agg=collections.defaultdict(lambda:[0,0]);e=0;exact=0
            for x in rs:
                er=x["ctc_edits"] if mode=="ctc" else x["output"]["edits"];e+=er;exact+=int(er==0);agg[x["speaker"]][0]+=er;agg[x["speaker"]][1]+=x["ref_chars"]
            scores[k+"_"+mode]=dict(edits=e,chars=n,cer=100*e/n,macro_cer=statistics.mean(100*e/n for e,n in agg.values()),exact=exact,speakers=len(agg),unfinished=None if mode=="ctc" else sum(not x["output"]["finished"] for x in rs))
    def contrast(mode):
        A=sorted(rows["A"],key=lambda x:x["pair"]);B=sorted(rows["B"],key=lambda x:x["pair"])
        qa=np.array([x["ctc_edits"] if mode=="ctc" else x["output"]["edits"] for x in A]);qb=np.array([x["ctc_edits"] if mode=="ctc" else x["output"]["edits"] for x in B]);na=np.array([x["ref_chars"] for x in A]);nb=np.array([x["ref_chars"] for x in B]);idx=np.random.default_rng(570127).integers(0,55,(10000,55));v=100*(qb[idx].sum(1)/nb[idx].sum(1)-qa[idx].sum(1)/na[idx].sum(1))
        return dict(B_minus_A=scores["B_"+mode]["cer"]-scores["A_"+mode]["cer"],ci=np.quantile(v,[.025,.975]).tolist())
    result=dict(state="verified",manifest_sha=MANIFEST,scores=scores,same_speaker_gap={k:contrast(k) for k in ("ctc","qwen")},triplets=55,dev_replay_speakers=11,train_independent_utterance_only=True,not_causal=True)
    (r/"verified-summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
