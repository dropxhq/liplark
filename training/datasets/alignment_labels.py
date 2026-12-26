"""Conservative frame supervision for timestamped local training transcripts.

No aligner dependency. No forced labels for zero/invalid spans or multi-character
units. Timestamps are in seconds relative to paired audio; actual A/V sync must
be checked separately. This is not a timestamp estimator.
"""
import math
from collections import Counter
from training.evaluation.cer import normalize

def frame_labels(transcript,items,*,frames,fps,audio_seconds):
    if frames<=0 or fps<=0 or not math.isfinite(fps) or not math.isfinite(audio_seconds) or audio_seconds<=0:
        raise ValueError("invalid audio/video geometry")
    ref=normalize(transcript)
    if not ref: raise ValueError("empty reference")
    units=[(normalize(x["text"]),float(x["start_time"]),float(x["end_time"])) for x in items]
    units=[u for u in units if u[0]]
    labels=[None]*frames
    reasons=Counter()
    if "".join(u[0] for u in units)!=ref:
        return dict(labels=labels,reference_chars=len(ref),valid_chars=0,valid_frames=0,
                    reasons={"transcript_mismatch":len(ref)},valid_fraction=0.0)
    duration=min(frames/fps,audio_seconds)
    conflict=set()
    # Check all time spans; retain their original order, never fabricate timing.
    for i,(text,start,end) in enumerate(units):
        if not math.isfinite(start) or not math.isfinite(end): continue
        for j,(other,s,e) in enumerate(units[:i]):
            if not math.isfinite(s) or not math.isfinite(e): continue
            if start<s or (start<e and s<end and start<end and s<e):
                conflict.update((i,j))
    valid=0
    for i,(text,start,end) in enumerate(units):
        reason=None
        if not math.isfinite(start) or not math.isfinite(end): reason="nonfinite"
        elif i in conflict: reason="overlap_or_nonmonotonic"
        elif len(text)!=1: reason="multiple_characters_per_span"
        elif start<0 or end>duration: reason="out_of_bounds"
        elif end<=start: reason="zero_or_negative_duration"
        else:
            chosen=[j for j in range(frames) if start <= (j+.5)/fps < end]
            if not chosen: reason="no_frame_center"
        if reason:
            reasons[reason]+=len(text)
            continue
        assert all(labels[j] is None for j in chosen)
        for j in chosen: labels[j]=text
        valid+=1
    assert sum(reasons.values())+valid==len(ref)
    return dict(labels=labels,reference_chars=len(ref),valid_chars=valid,
                valid_frames=sum(x is not None for x in labels),reasons=dict(reasons),
                valid_fraction=valid/len(ref))
