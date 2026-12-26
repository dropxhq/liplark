"""Local JSON-lines worker. A private pair of pipes belongs to one app instance."""
import argparse
from contextlib import redirect_stdout
import json
import sys
import threading
import time

from runtime.utterance import recognize_segment
from runtime.vision import FPS, crop, template


def frames(source, stop, cancel):
    import cv2
    live = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise OSError("无法打开视频源")
        rate = cap.get(cv2.CAP_PROP_FPS) or FPS
        index = 0
        while not stop.is_set() and not cancel.is_set():
            ok, frame = cap.read()
            if not ok:
                if live:
                    raise OSError("摄像头中断")
                return
            stamp = time.monotonic() if live else index / rate
            yield stamp, frame
            index += 1
    finally:
        cap.release()


def capture(source, model, stop, cancel, emit, metrics):
    import mediapipe as mp
    reference = template()
    with mp.solutions.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=False) as tracker:
        def observe(frame):
            return crop(frame, tracker, reference)

        if not stop.is_set() and not cancel.is_set():
            emit("status", "请无声说一句话")
        recognize_segment(frames(source, stop, cancel), observe, model, stop, cancel, emit, metrics)


class Service:
    def __init__(self, model, output, run=capture):
        self.model = model
        self.output = output
        self.run = run
        self.lock = threading.Lock()
        self.active = None
        self.thread = None

    def command(self, command, session):
        if not session:
            return
        with self.lock:
            if command == "start":
                if self.active:
                    if session != self.active:
                        self.output(session, 1, "error", "上一句仍在结束，请重试")
                    return
                self.active = session
                self.stop = threading.Event()
                self.cancel = threading.Event()
                self.thread = threading.Thread(target=self._run, args=(session,))
                self.thread.start()
            elif session == self.active:
                if command == "stop":
                    self.stop.set()
                elif command == "cancel":
                    self.cancel.set()
                    self.stop.set()

    def _run(self, session):
        seq = 0

        def emit(kind, text):
            nonlocal seq
            with self.lock:
                if self.cancel.is_set() or self.active != session:
                    return
                seq += 1
                self.output(session, seq, kind, text)

        try:
            self.run(0, self.model, self.stop, self.cancel, emit, {"partial": None})
        except Exception:
            emit("error", "检查摄像头权限、设备和模型")
        finally:
            with self.lock:
                self.active = None

    def close(self):
        self.command("cancel", self.active)
        if self.thread:
            self.thread.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="回放单句静音视频")
    args = parser.parse_args()
    channel = sys.stdout

    def output(session, seq, kind, text):
        print(json.dumps(dict(session=session, seq=seq, kind=kind, text=text), ensure_ascii=False),
              file=channel, flush=True)

    with redirect_stdout(sys.stderr):
        from models.cnvsrc import Recognizer
        model = Recognizer()
        if args.video:
            metrics = {"partial": None}
            seq = 0

            def report(kind, text):
                nonlocal seq
                seq += 1
                output("replay", seq, kind, text)

            capture(args.video, model, threading.Event(), threading.Event(), report, metrics)
            print(json.dumps(metrics), file=channel)
            return
        service = Service(model, output)
        output("", 0, "ready", "")
        try:
            for line in sys.stdin:
                request = json.loads(line)
                service.command(request["command"], request["session"])
        finally:
            service.close()


if __name__ == "__main__":
    main()
