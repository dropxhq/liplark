"""Check camera-crop/official-crop parity with the fixed 11 validation pairs.

CPU-only preprocessing; no audio, text-driven timing, tuning, or training.
Keep all samples (including failed tracking), preserve a missing-frame mask,
and compare common timestamps without searching for a best offset.
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import shutil
import tempfile
import time
import zipfile

# Limit CPU before importing native libraries.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "2"

import cv2
import mediapipe as mp
import numpy as np

from runtime.legacy_cli import crop
from runtime.paths import MODELS
from training.datasets.select_raw_face_train_ranges import guard

FPS = 25


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def extract_member(z, name, out):
    with z.open(name) as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def decode(path, raw, template, run):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("video decode unavailable")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    expected = 30 if raw else 25
    if abs(source_fps - expected) > 0.01:
        raise ValueError(f"unexpected source fps {source_fps}")
    frames, valid, src_times, target_times, apertures = [], [], [], [], []
    i, tick = 0, 0
    try:
        # Start a new tracker per clip; no state carried between speakers.
        if raw:
            tracker = mp.solutions.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=False)
        else:
            tracker = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                stamp = i / source_fps
                i += 1
                if i % 120 == 0:
                    guard(run)
                if stamp + 1e-6 < tick / FPS:
                    continue
                # Same causal frame selection as the local camera runtime.
                # Fixed 25 Hz time grid, including missing observations;
                # evaluate a deterministic 0 placeholder only with mask reported.
                if raw:
                    obs = crop(frame, tracker, template)
                    good = obs is not None
                    patch, aperture = obs if good else (np.zeros((88,88), dtype=np.uint8), float("nan"))
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if gray.shape != (96,96):
                        raise ValueError(f"unexpected official crop {gray.shape}")
                    patch, aperture, good = gray[4:92,4:92], float("nan"), True
                target_times.append(tick / FPS)
                src_times.append(stamp)
                frames.append(patch.copy())
                valid.append(good)
                apertures.append(aperture)
                tick += 1
        finally:
            if tracker is not None:
                tracker.close()
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("no decoded frames")
    return dict(frames=np.stack(frames), valid=np.asarray(valid,dtype=bool),
                src_times=np.asarray(src_times), target_times=np.asarray(target_times),
                aperture=np.asarray(apertures), raw_frame_count=i, source_fps=source_fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=pathlib.Path, required=True)
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--pair-manifest", type=pathlib.Path)
    p.add_argument("--expected-clips", type=int, default=11)
    args = p.parse_args()
    os.umask(0o077)
    assert os.getpriority(os.PRIO_PROCESS, 0) >= 15
    run, data = args.run, args.data
    run.mkdir(parents=True, exist_ok=True)
    guard(run, True)
    cv2.setNumThreads(2)
    face = data / "raw-face-20261225"
    fixed = args.pair_manifest or face / "vlm-paired-probe-20261225/manifest.json"
    rows = [x for x in json.loads(fixed.read_text()) if not x["negative"]]
    assert len(rows)==args.expected_clips and len({x["id"] for x in rows})==args.expected_clips and len({x["speaker"] for x in rows})==11
    members = json.loads((face / "face-val-manifest.json").read_text())["members"]
    template = np.load(MODELS / "cnv/preparation/20words_mean_face.npy")[[28,33,36,39,42,45,48,54]]
    state = dict(manifest_sha256=digest(fixed), total=len(rows), samples=[], state="running")
    summary = run / "summary.json"
    if summary.exists():
        old = json.loads(summary.read_text())
        assert old["manifest_sha256"]==state["manifest_sha256"]
        state = old
        for rec in state["samples"]:
            assert digest(run / (rec["id"]+".npz"))==rec["npz_sha256"]
    done = {x["id"] for x in state["samples"]}
    with zipfile.ZipFile(face/"val.zip") as rawzip, zipfile.ZipFile(data/"processed_val.zip") as lipzip:
        for row in rows:
            ident = row["id"]
            if ident in done:
                continue
            guard(run)
            with tempfile.TemporaryDirectory(dir=run) as temp:
                temp=pathlib.Path(temp)
                extract_member(rawzip,members[ident],temp/"face.mp4")
                extract_member(lipzip,f"processed_val/{ident}.mp4",temp/"mouth.mp4")
                raw=decode(temp/"face.mp4",True,template,run)
                mouth=decode(temp/"mouth.mp4",False,template,run)
            n=min(len(raw["frames"]),len(mouth["frames"]))
            mask=raw["valid"][:n]
            # No fitted geometric or temporal offset. Pixel agreement is only
            # a rough diagnostic; lighting/warp differences are expected.
            mae=[]; corr=[]
            for k in np.flatnonzero(mask):
                a=raw["frames"][k].astype(np.float32)
                b=mouth["frames"][k].astype(np.float32)
                mae.append(float(np.mean(np.abs(a-b))))
                if a.std()>1e-6 and b.std()>1e-6:
                    corr.append(float(np.corrcoef(a.ravel(),b.ravel())[0,1]))
            out=run/(ident+".npz")
            tmp=run/(ident+".part.npz")
            np.savez_compressed(tmp, raw=raw["frames"], official=mouth["frames"],
                raw_valid=raw["valid"], raw_times=raw["src_times"], raw_ticks=raw["target_times"],
                official_times=mouth["src_times"], official_ticks=mouth["target_times"],
                aperture=raw["aperture"])
            tmp.replace(out)
            rec=dict(id=ident,speaker=row["speaker"],raw_frames=len(raw["frames"]),
                     official_frames=len(mouth["frames"]),raw_source_frames=raw["raw_frame_count"],
                     raw_valid=int(raw["valid"].sum()),raw_missing=int((~raw["valid"]).sum()),
                     paired_valid=int(mask.sum()),overlap=n,
                     duration_delta_s=raw["raw_frame_count"]/30-mouth["raw_frame_count"]/25,
                     median_mae=float(np.median(mae)) if mae else None,
                     median_corr=float(np.median(corr)) if corr else None,
                     npz_sha256=digest(out))
            state["samples"].append(rec)
            atomic_json(summary,state)
            print(json.dumps(rec),flush=True)
    assert {r["id"] for r in state["samples"]}=={r["id"] for r in rows}
    state["state"]="complete"
    state["raw_valid"]=sum(v["raw_valid"] for v in state["samples"])
    state["raw_frames"]=sum(v["raw_frames"] for v in state["samples"])
    state["coverage"]=state["raw_valid"]/state["raw_frames"]
    state["full_tracking_clips"]=sum(v["raw_missing"]==0 for v in state["samples"])
    atomic_json(summary,state)
    print("COMPLETE",state["coverage"],state["full_tracking_clips"],flush=True)

if __name__=="__main__":
    main()
