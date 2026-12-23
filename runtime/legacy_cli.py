"""Local Mandarin visual speech recognition from a camera or video."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

from models.cnvsrc import Recognizer
from apps.macos.input_field import input_field
from runtime.paths import MODELS

FPS = 25


def crop(frame, tracker, reference):
    result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        return None
    points = result.multi_face_landmarks[0].landmark
    size = np.array(frame.shape[1::-1])
    # Correspondences to the eight stable 68-point landmarks in CNVSRC.
    observed = np.float32([[points[i].x, points[i].y]
                           for i in (6, 2, 33, 133, 362, 263, 61, 291)]) * size
    if np.linalg.norm(observed[2] - observed[5]) < 16:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(observed, reference, method=cv2.LMEDS)
    if matrix is None:
        return None
    mouth = observed[-2:].mean(axis=0)
    matrix[:, 2] += 43.5 - (matrix[:, :2] @ mouth + matrix[:, 2])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    upper, lower = (np.array([points[i].x, points[i].y]) * size for i in (13, 14))
    aperture = np.linalg.norm(upper - lower) / max(1, np.linalg.norm(observed[-2] - observed[-1]))
    return cv2.warpAffine(gray, matrix, (88, 88)), aperture


def run(source, recognize, reference, insert=None):
    template = np.load(MODELS / "cnv/preparation/20words_mean_face.npy")[[28, 33, 36, 39, 42, 45, 48, 54]]
    live = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("无法打开视频源，请检查路径或摄像头权限。")
    frames = []
    apertures = []
    pending = None
    epoch = 0
    track = 0
    finals = []
    dropped = 0
    sampled = 0
    delays = {}
    missing = False
    started = time.monotonic()
    first_segment_wall = started
    segment_start = next_tick = 0.
    previous = None
    source_fps = cap.get(cv2.CAP_PROP_FPS) or FPS

    def publish(wait=False):
        nonlocal pending
        if pending and (wait or pending[0].done()):
            future, version, tracking_id, final, begin, end = pending
            text = future.result()
            pending = None
            if tracking_id == track and (version == epoch or final):
                if final not in delays:
                    delays[final] = time.monotonic() - submitted_segment_wall
                label = "定稿" if final else "临时"
                print(f"[{begin:.2f}–{end:.2f}s {label}] {text or '…'}", flush=True)
                if final and insert and text.strip():
                    insert(text)
                if final and reference:
                    finals.append(text)

    try:
        with ThreadPoolExecutor(max_workers=1) as worker, mp.solutions.face_mesh.FaceMesh(
            max_num_faces=2, refine_landmarks=False
        ) as tracker:
            started = time.monotonic()
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                stamp = time.monotonic() - started if live else index / source_fps
                index += 1
                publish()
                if stamp + 1e-6 < next_tick:
                    continue
                sampled += 1
                if previous is None:
                    next_tick = stamp
                observation = crop(frame, tracker, template)
                if observation is None or (previous is not None and stamp - previous > .25):
                    if frames:
                        print("[跟踪中断，清除临时字幕]", flush=True)
                    frames.clear()
                    apertures.clear()
                    epoch += 1
                    track += 1
                    next_tick = stamp
                if observation is None and not missing:
                    print("[等待单人正面画面]", flush=True)
                missing = observation is None
                previous = stamp
                if observation is None:
                    continue
                patch, aperture = observation
                while next_tick <= stamp + 1e-6:
                    if not frames:
                        segment_start = next_tick
                        first_segment_wall = time.monotonic()
                    frames.append(patch)
                    apertures.append(aperture)
                    next_tick += 1 / FPS
                    final = len(frames) == 3 * FPS
                    if len(frames) % FPS:
                        continue
                    publish(wait=not live)
                    moving = not insert or np.ptp(apertures) >= 0.06
                    if not moving:
                        if final:
                            print("[等待嘴唇运动]", flush=True)
                    elif pending is None:
                        submitted_segment_wall = first_segment_wall
                        pending = (worker.submit(recognize, frames.copy()), epoch, track, final, segment_start, next_tick)
                    elif final:
                        dropped += 1
                        print("[推理积压，跳过本段]", flush=True)
                    if final:
                        frames.clear()
                        apertures.clear()
                        epoch += 1
            if live:
                return
            publish(wait=True)
            if len(frames) >= 5:
                submitted_segment_wall = first_segment_wall
                pending = (worker.submit(recognize, frames), epoch, track, True, segment_start, next_tick)
                publish(wait=True)
    finally:
        cap.release()
    for final, delay in delays.items():
        print(f"{'首个定稿' if final else '首个临时字幕'}耗时 {delay:.2f}s", file=sys.stderr)
    print(f"处理 {sampled / max(time.monotonic() - started, 1e-6):.1f} 帧/秒", file=sys.stderr)
    print(f"过载跳过 {dropped} 段", file=sys.stderr)
    if reference:
        expected = "".join(reference.split())
        actual = "".join("".join(finals).split())
        row = list(range(len(actual) + 1))
        for i, a in enumerate(expected, 1):
            nxt = [i]
            for j, b in enumerate(actual, 1):
                nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(a != b)))
            row = nxt
        print(f"CER {row[-1] / len(expected):.1%}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--video")
    sources.add_argument("--camera", type=int)
    parser.add_argument("--reference", help="视频的人工逐字稿，用于计算 CER")
    parser.add_argument("--type", action="store_true", help="将摄像头定稿文字输入 macOS 目标输入框")
    args = parser.parse_args(argv)
    if args.type and (sys.platform != "darwin" or args.camera is None):
        parser.error("--type 需要 macOS 和 --camera")
    if args.reference is not None and (not args.reference.strip() or args.camera is not None):
        parser.error("--reference 需要视频和非空参考文字")
    try:
        model = Recognizer()
        with (input_field() if args.type else nullcontext()) as insert:
            run(args.video if args.video else args.camera, model, args.reference, insert)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
