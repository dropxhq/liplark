"""Paired development smoke test against existing Exp39 predictions, no weight updates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from zipfile import ZipFile

from runtime.service import capture
from training.evaluation.cer import corpus_metrics, edit_distance, normalize


def samples(data):
    face = data / "raw-face-20261225"
    run = face / "crop-parity-fixed647-20261225"
    members = json.loads((face / "face-val-manifest.json").read_text())["members"]
    manifest = data / "qwen-asr-vision/ctc-prefix-fusion-20261224/manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    features = run / "recrop-feature-manifest.json"
    feature_digest = hashlib.sha256(features.read_bytes()).hexdigest()
    rows = {r["index"]: r for r in json.loads(manifest.read_text())["rows"]}
    seen = set()
    for row in json.loads(features.read_text())["rows"]:
        speaker = row["id"].split("_")[0]
        if row["condition"] != "real" or speaker in seen or row["frames"] > 200:
            continue
        index = row["index"]
        record = json.loads((run / "qwen-recrop-results" / f"{index:04d}.json").read_text())
        ref = rows[index]["ref"]
        if (record["id"] != row["id"] or rows[index]["id"] != row["id"]
                or record["condition"] != "real" or record["feature_sha"] != row["feature_sha"]
                or record["ref_sha"] != hashlib.sha256(ref.encode()).hexdigest()
                or record["config"]["source_manifest_sha"] != digest
                or record["config"]["recrop_feature_manifest_sha"] != feature_digest):
            raise ValueError(f"manifest mismatch at {index}")
        seen.add(speaker)
        yield index, members[row["id"]], ref, record["output"]["pred"]


def main():
    from models.cnvsrc import Recognizer
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    model = Recognizer()
    baseline, experiment, oracle = [], [], []
    with ZipFile(args.data / "raw-face-20261225/val.zip") as archive, tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "video.mp4"
        for index, member, ref, prediction in samples(args.data):
            original = Path(tmp) / "face.mp4"
            original.write_bytes(archive.read(member))
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(original),
                            "-map", "0:v:0", "-an", "-c:v", "copy", str(clip)],
                           check=True)
            original.unlink()
            metrics = {"partial": None}
            results = []

            def collect(kind, text, alternatives=()):
                if kind == "final":
                    results.extend([text, *alternatives])

            capture(str(clip), model, threading.Event(), threading.Event(), collect, metrics)
            metrics["candidates"] = len(results)
            baseline.append((ref, results[0] if results else ""))
            best = min(results, key=lambda s: edit_distance(normalize(ref), normalize(s)), default="")
            oracle.append((ref, best))
            experiment.append((ref, prediction))
            print(json.dumps(dict(index=index, **metrics)), flush=True)
    if not baseline:
        raise ValueError("no matching real clips")
    print(json.dumps(dict(cnvsrc=corpus_metrics(baseline),
                          oracle_top3=corpus_metrics(oracle), exp39_cached=corpus_metrics(experiment))))


if __name__ == "__main__":
    main()
