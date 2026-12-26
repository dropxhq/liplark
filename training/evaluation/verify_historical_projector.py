"""Independent CPU final verification of Exp34 against immutable Exp29."""
import argparse,collections,hashlib,json,pathlib,statistics
from training.evaluation.cer import edit_distance
from training.evaluation.ctc_prefix_experiment import sha
from training.evaluation.prefix_kv_audit import checked_reference,differences
from training.experiments.historical_projector import REFSHA,BRIDGE
from training.experiments.projector_copy_teacher import MODEL
TRAIN="391dac74d623a3df0d4160f05b7b010fa29a61b7c8e8a8dc2de7ecada254f5fb"
CK="4a3193decd2225b39fbfbb80683ca255dfc4e84446345ee86e2b9ad46ca6afd9"
BPROJ="7f05c47d9d0efb4b51ab59ae4a53a246abf613244703cdd42fe26c3d79c24f32"
ORIG="81de02be787197dfcd50cf06cad173a9c8ab91d654b4b0b302a723f4ff9ecaba"
def components(a,b):
    # Deterministic minimum-edit alignment, ties diagonal then deletion then insertion.
    prev=[(j,0,0,j) for j in range(len(b)+1)]
    for i,x in enumerate(a,1):
        curr=[(i,0,i,0)]
        for j,y in enumerate(b,1):
            k,s,d,z=prev[j-1];diag=(k+(x!=y),s+(x!=y),d,z)
            k,s,d,z=prev[j];dele=(k+1,s,d+1,z)
            k,s,d,z=curr[-1];ins=(k+1,s,d,z+1)
            curr.append(min((diag,dele,ins),key=lambda q:q[0]))
        prev=curr
    return prev[-1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=pathlib.Path,required=True);p.add_argument("--run",type=pathlib.Path,required=True);a=p.parse_args()
    root=a.data/"qwen-asr-vision";ref=root/"ctc-prefix-fusion-20261224";r=a.run
    assert json.loads((r/"status.json").read_text())["state"]=="complete"
    assert sha(ref/"manifest.json")==REFSHA and sha(r/"train-manifest.json")==TRAIN and sha(r/"B-final.pt")==CK
    train=json.loads((r/"train-manifest.json").read_text());assert train["reference_manifest"]==REFSHA and train["source_bridge"]==BRIDGE and train["steps"]==2176
    assert collections.Counter(x["row"]["condition"] for x in train["rows"])=={"real":2048,"still":32}
    assert sha(root/"balanced-scale-8192-20261223/control_final.pt")==BRIDGE
    assert sha(a.data/"meta_train.csv")==train["metadata_sha"] and sha(root/"model/model.safetensors")==MODEL
    import torch
    torch.set_num_threads(2)
    def weights(d):
        h=hashlib.sha256()
        for k,t in d.items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    d=torch.load(r/"B-final.pt",map_location="cpu",weights_only=True);cfg=d["config"]
    assert d["n"]==2176 and cfg["train_manifest"]==TRAIN and cfg["reference_manifest"]==REFSHA and cfg["source_bridge"]==BRIDGE and cfg["model"]==MODEL and cfg["original_projector_sha"]==ORIG and weights(d["visual_projector"])==d["projector_sha"]==BPROJ and BPROJ!=ORIG
    b=torch.load(root/"balanced-scale-8192-20261223/control_final.pt",map_location="cpu",weights_only=True)
    assert b["n"]==8704 and b["name"]=="control" and weights(b["bridge"])==cfg["bridge_weight_sha"];del b,d
    m=json.loads((ref/"manifest.json").read_text());assert len(m["rows"])==647
    assert collections.Counter(x["condition"] for x in m["rows"])=={"real":495,"shuffled":88,"still":64}
    assert len(list((r/"A-smoke").glob("*.json")))==15 and len(list((r/"B-eval").glob("*.json")))==647
    pairs=[]
    for row in m["rows"]:
        i=row["index"];name=f"{i:04d}.json";path=ref/"full"/name
        old=checked_reference(REFSHA,row,json.loads(path.read_text()));base=old["arms"][2]
        if i in m["smoke"]:
            s=json.loads((r/"A-smoke"/name).read_text());assert s["row"]==row and s["config"]==cfg and s["checkpoint_sha"] is None and s["reference_sha"]==sha(path)
            assert s["greedy"]==old["native_greedy"] and s["greedy_truncated"]==old["native_truncated"] and not differences(base,s["fusion"])
        new=json.loads((r/"B-eval"/name).read_text());assert new["row"]==row and new["config"]==cfg and new["checkpoint_sha"]==CK and new["reference_sha"]==sha(path)
        f=new["fusion"];assert f["beta"]==.3 and f["edits"]==edit_distance(row["ref"],f["pred"]) and new["greedy_edits"]==edit_distance(row["ref"],new["greedy"])
        assert f["seconds"]>=0 and len(f["tokens"])<=96
        av=dict(base,greedy=old["native_greedy"],greedy_truncated=old["native_truncated"],greedy_edits=edit_distance(row["ref"],old["native_greedy"]))
        bv=dict(f,greedy=new["greedy"],greedy_truncated=new["greedy_truncated"],greedy_edits=new["greedy_edits"])
        pairs.append((row,av,bv))
    def stats(rows,n):
        chars=sum(len(x[0]["ref"]) for x in rows);edits=sum(x[n]["edits"] for x in rows);g=sum(x[n]["greedy_edits"] for x in rows)
        c=[components(x[0]["ref"],x[n]["pred"]) for x in rows];s=list(map(sum,zip(*c)));assert edits==s[0]
        return dict(clips=len(rows),chars=chars,edits=edits,cer=100*edits/chars if chars else None,greedy_cer=100*g/chars if chars else None,exact=sum(x[0]["ref"]==x[n]["pred"] for x in rows),nonempty=sum(bool(x[n]["pred"]) for x in rows),no_eos=sum(not x[n]["finished"] for x in rows),greedy_truncated=sum(x[n]["greedy_truncated"] for x in rows),exhausted=sum(x[n]["exhausted"] for x in rows),incomplete_utf8=sum(x[n]["incomplete_utf8"] for x in rows),predicted_chars=sum(len(x[n]["pred"]) for x in rows),substitutions=s[1],deletions=s[2],insertions=s[3],median_seconds=statistics.median(x[n]["seconds"] for x in rows))
    real=[x for x in pairs if x[0]["condition"]=="real"];assert len(real)==495 and sum(len(x[0]["ref"]) for x in real)==19730
    out={"arms":{}}
    for name,n in (("A",1),("B",2)):
        groups={c:stats([x for x in pairs if x[0]["condition"]==c],n) for c in ("real","still","shuffled")}
        speakers={sp:stats([x for x in real if x[0]["id"].split("_")[0]==sp],n) for sp in sorted({x[0]["id"].split("_")[0] for x in real})}
        tags={tag:stats([x for x in real if x[0]["tag"]==tag],n) for tag in sorted({x[0]["tag"] for x in real})}
        out["arms"][name]=dict(groups=groups,speakers=speakers,tags=tags,macro_cer=statistics.mean(x["cer"] for x in speakers.values()))
    assert out["arms"]["A"]["groups"]["real"]["edits"]==11376
    assert out["arms"]["A"]["groups"]["real"]["greedy_cer"]==100*13233/19730
    out["paired"]=dict(improved=sum(b["edits"]<a["edits"] for _,a,b in real),worse=sum(b["edits"]>a["edits"] for _,a,b in real),same=sum(b["edits"]==a["edits"] for _,a,b in real))
    (r/"verified-summary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False))
    print(json.dumps({name:{"groups":v["groups"],"macro_cer":v["macro_cer"]} for name,v in out["arms"].items()},ensure_ascii=False));print(out["paired"])
if __name__=="__main__":main()
