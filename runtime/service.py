"""Local JSON-lines worker. A private pair of pipes belongs to one app instance."""
import argparse
from contextlib import redirect_stdout
import json
import sys
import threading
import time

from runtime.utterance import recognize_segment
from runtime.vision import FPS, crop, template


class CaptureError(Exception):
    """Known camera failure; message is safe to send to the UI."""


def frames(source, stop, cancel):
    import cv2
    live = isinstance(source, int)
    if stop.is_set() or cancel.is_set():
        return
    cap = cv2.VideoCapture(source)
    try:
        if stop.is_set() or cancel.is_set():
            return
        if not cap.isOpened():
            raise CaptureError("CAMERA_OPEN: 无法打开视频源")
        rate = cap.get(cv2.CAP_PROP_FPS) or FPS
        index = 0
        while not stop.is_set() and not cancel.is_set():
            ok, frame = cap.read()
            if stop.is_set() or cancel.is_set():
                return
            if not ok:
                if live:
                    raise CaptureError("CAMERA_READ: 摄像头中断")
                return
            stamp = time.monotonic() if live else index / rate
            yield stamp, frame
            index += 1
    finally:
        cap.release()


def capture(source, model, stop, cancel, emit, metrics):
    import mediapipe as mp
    if stop.is_set() or cancel.is_set():
        if not cancel.is_set():
            emit("empty", "采集尚未就绪，请重新输入")
        return
    reference = template()
    with mp.solutions.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=False) as tracker:
        ready = False

        def observe(frame):
            nonlocal ready
            observation = crop(frame, tracker, reference)
            if observation is not None and not ready and not stop.is_set() and not cancel.is_set():
                ready = True
                emit("capture_ready", "请无声说一句话")
            return observation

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

        def emit(kind, text, **extra):
            nonlocal seq
            with self.lock:
                if self.cancel.is_set() or self.active != session:
                    return
                seq += 1
                self.output(session, seq, kind, text, **extra)

        try:
            self.run(0, self.model, self.stop, self.cancel, emit, {"partial": None})
        except CaptureError as exc:
            emit("error", str(exc))
        except Exception:
            emit("error", "INFERENCE: 识别失败，请检查模型与运行环境")
        finally:
            with self.lock:
                self.active = None
                # Always acknowledge completion, even after cancellation. The UI
                # must not start a new session until resources are released.
                seq += 1
                self.output(session, seq, "idle", "")

    def close(self):
        self.command("cancel", self.active)
        if self.thread:
            self.thread.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="回放单句静音视频")
    args = parser.parse_args()
    channel = sys.stdout

    def output(session, seq, kind, text, **extra):
        print(json.dumps(dict(session=session, seq=seq, kind=kind, text=text, **extra), ensure_ascii=False),
              file=channel, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            from models.cnvsrc import Recognizer
            model = Recognizer()
        except (Exception, SystemExit):
            if args.video:
                raise
            output("", 0, "startup_error", "MODEL_LOAD: 检查 Python 依赖和模型权重")
            return
        if args.video:
            metrics = {"partial": None}
            seq = 0

            def report(kind, text, **extra):
                nonlocal seq
                seq += 1
                output("replay", seq, kind, text, **extra)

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
