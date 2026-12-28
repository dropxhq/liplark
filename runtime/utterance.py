"""One push-to-talk utterance, with at most one speculative decode."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import monotonic

from runtime.vision import FPS

MAX_FRAMES = 10 * FPS
MIN_FRAMES = 5
MAX_MISSING = 3


@dataclass
class Segment:
    frames: list = field(default_factory=list)
    apertures: list = field(default_factory=list)
    last: float | None = None
    tick: float = 0
    generation: int = 0
    missing: int = 0

    def reset(self):
        self.frames.clear()
        self.apertures.clear()
        self.generation += 1
        self.last = None
        self.missing = 0

    def append(self, stamp, observation):
        if self.last is not None and not 0 < stamp - self.last <= .25:
            self.reset()
        if observation is None:
            self.missing += 1
            if self.missing > MAX_MISSING and self.frames:
                self.reset()
            return
        self.missing = 0
        if self.last is None:
            self.tick = stamp
        self.last = stamp
        patch, aperture = observation
        while self.tick <= stamp + 1e-6 and len(self.frames) < MAX_FRAMES:
            self.frames.append(patch)
            self.apertures.append(aperture)
            self.tick += 1 / FPS

    def moving(self):
        return len(self.frames) >= MIN_FRAMES and max(self.apertures) - min(self.apertures) >= .06


def recognize_segment(source, observe, model, stop, cancel, emit, metrics, clock=monotonic):
    """Source yields timestamped frames. Release it before waiting on the decoder."""
    def decode(frames):
        if hasattr(model, "candidates"):
            return model.candidates(frames)
        text = model(frames).strip()
        return [text] if text else []

    segment = Segment()
    pending = None
    submitted = None
    metrics["partial"] = None
    started = clock()
    seen = 0
    skipped = 0
    last_preview = 0
    warned = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for stamp, frame in source:
                if cancel.is_set() or stop.is_set():
                    break
                if (segment.last is not None and stamp > segment.last
                        and stamp + 1e-6 < segment.tick):
                    skipped += 1
                    continue
                seen += 1
                had_frames = bool(segment.frames)
                generation = segment.generation
                segment.append(stamp, observe(frame))
                if generation != segment.generation and had_frames:
                    # Never offer only the suffix of an interrupted utterance.
                    emit("empty", "口型追踪中断，请重新输入整句")
                    return
                if not segment.frames and not warned:
                    emit("status", "请保持单人正面，露出嘴部")
                    warned = True
                if pending and pending.done():
                    if submitted == segment.generation and not cancel.is_set():
                        choices = pending.result()
                        if choices:
                            emit("partial", choices[0])
                            if metrics["partial"] is None:
                                metrics["partial"] = clock() - started
                    pending = None
                if len(segment.frames) >= MAX_FRAMES:
                    emit("empty", "单句过长，请分段输入")
                    return
                if len(segment.frames) >= last_preview + FPS and segment.moving() and pending is None:
                    submitted = segment.generation
                    pending = pool.submit(decode, segment.frames.copy())
                    last_preview = len(segment.frames)
        finally:
            source.close()
            metrics.update(processed=seen, skipped=skipped, capture_seconds=clock() - started)
        if cancel.is_set():
            return
        if segment.missing or not segment.moving():
            emit("empty", "有效口型过短或嘴部运动不足")
            return
        if pending and submitted == segment.generation and last_preview == len(segment.frames):
            choices = pending.result()
        else:
            if pending:
                pending.result()
            if cancel.is_set():
                return
            choices = pool.submit(decode, segment.frames).result()
        if not cancel.is_set():
            metrics["final"] = clock() - started
            if len(choices) > 1:
                emit("final", choices[0], alternatives=choices[1:3])
            elif choices:
                emit("final", choices[0])
            else:
                emit("empty", "未识别到文字")
