import sys
import threading
import time

import cv2
import numpy as np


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
        return capture

    def _run(self) -> None:
        capture = self._open()
        if not capture.isOpened():
            self.failed = True
            return
        try:
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                timestamp = time.monotonic()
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
        """Returns the most recent frame with its capture time (time.monotonic seconds)."""
        with self._lock:
            return self._frame, self._timestamp

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
