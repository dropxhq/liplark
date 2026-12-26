"""Immutable ablation 29 reference checks for ablation 30."""
from .cer import normalize, edit_distance

CONFIG = dict(beta=[0.0,0.1,0.3],width=4,k=16,steps=96)
FIELDS = ("beta","pred","tokens","finished","exhausted","incomplete_utf8","edits","stats")

def checked_reference(mh, r, record):
    for field, expected in (("manifest_sha",mh),("index",r["index"]),
                            ("id",r["id"]),("condition",r["condition"]),
                            ("tag",r["tag"]),("n",len(r["ref"])),("config",CONFIG)):
        if record[field] != expected:
            raise ValueError(f"reference {field} mismatch")
    if record["native_greedy"] != normalize(r["qwen_pred"]):
        raise ValueError("reference native greedy mismatch")
    if [x["beta"] for x in record["arms"]] != CONFIG["beta"]:
        raise ValueError("reference beta mismatch")
    for arm in record["arms"]:
        if edit_distance(r["ref"],arm["pred"]) != arm["edits"]:
            raise ValueError("reference CER mismatch")
    return record

def differences(a,b):
    return [k for k in FIELDS if a[k] != b[k]]

def summarize_decisions(reference_options, candidate_options):
    reference_ids = [t for t,_ in reference_options]
    candidate_ids = [t for t,_ in candidate_options]
    reference_lp = dict(reference_options)
    candidate_lp = dict(candidate_options)
    common = reference_lp.keys() & candidate_lp.keys()
    return dict(order_equal=reference_ids==candidate_ids,
                set_equal=set(reference_ids)==set(candidate_ids),
                max_common_logp_error=max((abs(reference_lp[t]-candidate_lp[t])
                                           for t in common),default=None))
