import threading
import unittest
from types import SimpleNamespace

import numpy as np

from runtime.service import Service, capture, frames
from runtime.utterance import MAX_FRAMES, Segment, recognize_segment
from runtime.vision import crop


def moving(count):
    return [(i, .1 * (i % 2)) for i in range(count)]


class UtteranceTests(unittest.TestCase):
    def replay(self, observations, model=lambda frames: "候选"):
        events = []
        metrics = {}
        self.released = False

        def source():
            try:
                for i, value in enumerate(observations):
                    yield i / 25, value
            finally:
                self.released = True

        recognize_segment(source(), lambda x: x, model, threading.Event(), threading.Event(),
                          lambda kind, text: events.append((kind, text)), metrics)
        self.assertTrue(self.released)
        return events

    def test_brief_tracking_loss_keeps_prefix(self):
        decoded = []

        def decode(frames):
            decoded.append(frames)
            return "候选"

        events = self.replay(moving(7) + [None] * 2 + moving(9), decode)
        self.assertEqual(decoded, [list(range(7)) + [0, 0] + list(range(9))])
        self.assertEqual([kind for kind, _ in events], ["final"])

    def test_long_tracking_loss_rejects_suffix(self):
        decoded = []
        events = self.replay(moving(7) + [None] * 4 + moving(10), lambda f: decoded.append(f) or "候选")
        self.assertEqual(decoded, [])
        self.assertEqual([kind for kind, _ in events], ["empty"])

    def test_no_face_static_or_interrupted(self):
        for observations in ([None] * 8, [(1, .01)] * 12, moving(8) + [None]):
            self.assertEqual(self.replay(observations)[-1][0], "empty")

    def test_multiple_faces_and_missing_landmarks(self):
        for faces in ([], [None, None]):
            tracker = SimpleNamespace(process=lambda _: SimpleNamespace(multi_face_landmarks=faces))
            self.assertIsNone(crop(np.zeros((10, 10, 3), dtype=np.uint8), tracker, None))

    def test_covered_mouth(self):
        from unittest.mock import patch
        points = [SimpleNamespace(x=.5, y=.5) for _ in range(468)]
        points[33].x, points[263].x = .25, .75
        face = SimpleNamespace(landmark=points)
        tracker = SimpleNamespace(process=lambda _: SimpleNamespace(multi_face_landmarks=[face]))
        frame = np.zeros((96, 96, 3), dtype=np.uint8)
        with patch("runtime.vision.cv2.estimateAffinePartial2D", return_value=(np.eye(2, 3), None)):
            self.assertIsNone(crop(frame, tracker, np.zeros((8, 2))))

    def test_stop_releases_source_before_final(self):
        stop = threading.Event()
        released = threading.Event()
        events = []

        def source():
            try:
                for i, observation in enumerate(moving(12)):
                    if i == 9:
                        stop.set()
                    yield i / 25, observation
            finally:
                released.set()

        def model(frames):
            self.assertTrue(released.is_set())
            self.assertEqual(len(frames), 9)
            return "文字"

        recognize_segment(source(), lambda x: x, model, stop, threading.Event(),
                          lambda *event: events.append(event), {})
        self.assertEqual(events, [("final", "文字")])

    def test_time_jump(self):
        segment = Segment()
        segment.append(.1, (1, .2))
        segment.append(.5, (2, .1))
        self.assertEqual(segment.frames, [2])
        segment.append(.3, (3, .2))
        self.assertEqual(segment.frames, [3])

    def test_limit(self):
        self.assertEqual(self.replay(moving(MAX_FRAMES + 5))[-1][0], "empty")

    def test_slow_preview_cannot_escape_track(self):
        gate = threading.Event()
        attempts = []

        def slow(frames):
            attempts.append(len(frames))
            gate.wait(2)
            return "旧结果"

        def lost():
            try:
                yield from moving(80)
                yield from [None] * 4
            finally:
                gate.set()

        events = self.replay(lost(), slow)
        self.assertEqual(attempts, [25])
        self.assertEqual([kind for kind, _ in events], ["empty"])

    def test_cancel_in_flight(self):
        entered = threading.Event()
        release = threading.Event()
        events = []

        def run(source, model, stop, cancel, emit, metrics):
            emit("partial", "预览")
            entered.set()
            release.wait(2)
            emit("final", "迟到")

        service = Service(None, lambda *event: events.append(event), run)
        service.command("start", "a")
        self.assertTrue(entered.wait(2))
        service.command("stop", "b")
        self.assertFalse(service.stop.is_set())
        service.command("cancel", "a")
        self.assertTrue(service.stop.is_set())
        release.set()
        service.close()
        self.assertEqual(events, [("a", 1, "partial", "预览"), ("a", 2, "idle", "")])
        self.assertFalse(service.thread.is_alive())


class CaptureTests(unittest.TestCase):
    def test_cancel_before_open(self):
        from unittest.mock import patch
        stop, cancel = threading.Event(), threading.Event()
        cancel.set()
        with patch("cv2.VideoCapture") as camera:
            self.assertEqual(list(frames(0, stop, cancel)), [])
            camera.assert_not_called()

    def test_cancel_during_open(self):
        from unittest.mock import Mock, patch
        stop, cancel = threading.Event(), threading.Event()
        camera = Mock()
        def open_camera(_):
            cancel.set()
            return camera
        with patch("cv2.VideoCapture", side_effect=open_camera):
            self.assertEqual(list(frames(0, stop, cancel)), [])
        camera.release.assert_called_once()
        camera.read.assert_not_called()

    def test_ready_after_first_valid_frame(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        events = []
        def source(*args):
            events.append("open")
            try:
                yield 0, None
                events.append("valid")
                yield .04, (1, .1)
            finally:
                events.append("release")
        with (patch("runtime.service.frames", side_effect=source),
              patch("runtime.service.template"),
              patch("mediapipe.solutions.face_mesh.FaceMesh", return_value=nullcontext(None)),
              patch("runtime.service.crop", side_effect=lambda frame, *_: frame)):
            capture(0, lambda _: "text", threading.Event(), threading.Event(),
                    lambda kind, _: events.append(kind), {})
        self.assertEqual(events, ["open", "status", "valid", "capture_ready", "release", "empty"])

    def test_busy_until_cancel_ack(self):
        entered, release = threading.Event(), threading.Event()
        events = []
        def run(source, model, stop, cancel, emit, metrics):
            entered.set()
            release.wait(2)
        service = Service(None, lambda *event: events.append(event), run)
        service.command("start", "a")
        self.assertTrue(entered.wait(1))
        service.command("cancel", "a")
        service.command("start", "b")
        self.assertEqual(events[0][:3], ("b", 1, "error"))
        release.set()
        service.close()
        self.assertEqual(events[-1], ("a", 1, "idle", ""))
        self.assertIsNone(service.active)


if __name__ == "__main__":
    unittest.main()
