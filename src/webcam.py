import sys
import threading
import time

import cv2
import numpy as np


REQUESTED_FPS = 30  # without asking, DirectShow often runs the camera at only ~24 fps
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
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture:
        # DirectShow opens much faster than the default MSMF backend on Windows.
        if sys.platform == "win32":
            capture = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        else:
            capture = cv2.VideoCapture(self.index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        capture.set(cv2.CAP_PROP_FPS, REQUESTED_FPS)
        return capture

    def _run(self) -> None:
        capture = self._open()
        if not capture.isOpened():
            self.failed = True
            return
        clock = FrameClock()
        try:
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                timestamp = clock.tick(time.perf_counter())
                # Mirror the image so moving a hand right moves it right on screen.
                frame = cv2.flip(frame, 1)
                with self._lock:
                    self._frame = frame
                    self._timestamp = timestamp
        finally:
            capture.release()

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
