import sys
import threading
import time
from collections import deque

import cv2
import numpy as np


REQUESTED_FPS = 30  # without asking, DirectShow often runs the camera at only ~24 fps
CAMERA_RESOLUTIONS = ((320, 240), (640, 480), (960, 540), (1280, 720), (1920, 1080))
DEFAULT_CAMERA_RESOLUTION = (640, 480)
# Frame timestamps. time.monotonic() only ticks every 15.6 ms on Windows, and frames reach us with
# 10-30 ms of jitter on top of that, so raw arrival times would make a 33 ms frame gap read anywhere
# from 16 to 60 ms. Flick power is distance / time between frames, so that jitter alone could halve or
# double a flick's power. Instead each frame is stamped on a steady frame clock: it advances by one
# frame period per frame and is pulled slowly toward the arrival times.
# A late frame (60 ms, then the next one 13 ms later) looks just like a dropped frame when it arrives,
# and late frames are far more common than drops here (this thread does nothing but read frames), so
# only a gap of more than DROP_GAP periods counts as dropped frames.
PERIOD_WINDOW = 30  # recent arrival intervals whose median is the frame period
DROP_GAP = 2.5  # frame periods
CLOCK_PULL = 0.1  # fraction of the clock's offset from the arrival time corrected per frame
CLOCK_RESYNC = 0.25  # seconds; a clock further off than this (a camera stall) jumps to the arrival time


class FrameRate:
    """Counts frames completed in the past second on a worker thread."""

    def __init__(self) -> None:
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def _discard_old_frames(self, now: float) -> None:
        while self._times and self._times[0] <= now - 1.0:
            self._times.popleft()

    def record(self, now: float) -> None:
        with self._lock:
            self._times.append(now)
            self._discard_old_frames(now)

    @property
    def fps(self) -> int:
        with self._lock:
            self._discard_old_frames(time.perf_counter())
            return len(self._times)


class FrameClock:
    """Steady capture timestamps from jittery frame arrival times (see above)."""

    def __init__(self) -> None:
        self.time: float | None = None
        self.last_arrival = 0.0
        self.intervals: list[float] = []

    def tick(self, arrival: float) -> float:
        if self.time is None or abs(arrival - self.time) > CLOCK_RESYNC:
            self.time, self.last_arrival, self.intervals = arrival, arrival, []
            return self.time
        interval = arrival - self.last_arrival
        self.last_arrival = arrival
        self.intervals = (self.intervals + [interval])[-PERIOD_WINDOW:]
        if len(self.intervals) < 5:
            self.time = arrival  # not enough frames yet to know the period
            return self.time
        period = float(np.median(self.intervals))
        steps = round(interval / period) if interval > DROP_GAP * period else 1
        self.time += steps * period
        self.time += CLOCK_PULL * (arrival - self.time)
        return self.time


class Webcam:
    """Reads webcam frames on a background thread so the game loop never blocks."""

    def __init__(self, index: int = 0, size: tuple[int, int] = (1280, 720)) -> None:
        self.index = index
        self.size = size
        self.failed = False
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._frame_rate = FrameRate()
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_resolution(self, size: tuple[int, int]) -> None:
        with self._lock:
            if size != self.size or self.failed:
                self.size = size
                self.failed = False
                self._frame = None

    def _open(self, size: tuple[int, int]) -> cv2.VideoCapture:
        # DirectShow opens much faster than the default MSMF backend on Windows.
        if sys.platform == "win32":
            capture = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        else:
            capture = cv2.VideoCapture(self.index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        capture.set(cv2.CAP_PROP_FPS, REQUESTED_FPS)
        return capture

    def _run(self) -> None:
        while self._running:
            with self._lock:
                size = self.size
                failed = self.failed
            if failed:
                time.sleep(0.05)
                continue
            self._capture(size)

    def _capture(self, size: tuple[int, int]) -> None:
        capture = self._open(size)
        clock = FrameClock()
        try:
            if not capture.isOpened():
                with self._lock:
                    if self.size == size:
                        self.failed = True
                return
            deadline = time.perf_counter() + 3.0
            while self._running and self.size == size:
                ok, frame = capture.read()
                arrival = time.perf_counter()
                if not ok:
                    if arrival >= deadline:
                        with self._lock:
                            if self.size == size:
                                self.failed = True
                                self._frame = None
                        return
                    time.sleep(0.01)
                    continue
                deadline = arrival + 3.0
                timestamp = clock.tick(arrival)
                # Mirror the image so moving a hand right moves it right on screen.
                frame = cv2.flip(frame, 1)
                with self._lock:
                    if self.size != size:
                        return
                    self._frame_rate.record(arrival)
                    self._frame = frame
                    # A new clock may start behind the previous stream's last timestamp.
                    self._timestamp = max(timestamp, self._timestamp + 0.0011)
        finally:
            capture.release()

    @property
    def fps(self) -> int:
        return self._frame_rate.fps

    def latest_frame(self) -> np.ndarray | None:
        """Returns the most recent BGR frame, or None until the camera delivers one."""
        with self._lock:
            return self._frame

    def latest(self) -> tuple[np.ndarray | None, float]:
        """Returns the most recent frame with its capture time (time.perf_counter seconds)."""
        with self._lock:
            return self._frame, self._timestamp

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
