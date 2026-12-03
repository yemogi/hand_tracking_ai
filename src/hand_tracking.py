"""Hand pose estimation and flick (finger snap) detection.

A flick is detected per hand as:
  1. CHARGE  - the thumb tip and the index or middle fingertip are pressed together for a moment.
  2. RELEASE - they snap apart within a short time window.
Whichever digit moved more relative to the palm is the one that flicked:
  - the index/middle finger snapping out  -> a forward flick
  - the thumb snapping out from under it   -> a thumb flick (hits backward / sideways)
The flick's direction and power come from how far and how fast that tip moved.
"""

import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from webcam import Webcam


# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
FLICK_FINGERS = {"index": INDEX_TIP, "middle": MIDDLE_TIP}  # fingers paired with the thumb
PALM_CENTER = (0, 5, 9, 13, 17)
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

# Flick tuning. Distances are in "hand sizes" (wrist to middle-finger knuckle length),
# so they work the same whether the hand is near or far from the camera.
CHARGE_DISTANCE = 0.45  # fingertip within this distance of the thumb tip counts as held
CHARGE_TIME = 0.12  # seconds the tips must be held together before a release counts as a flick
RELEASE_DISTANCE = 0.9  # tips further apart than this count as released
RELEASE_WINDOW = 0.25  # seconds allowed between the last held frame and the released frame
# Flick speed is the flicking tip's peak speed relative to the palm, in real-world m/s
# (from MediaPipe's metric world landmarks, so it doesn't depend on camera distance).
MIN_FLICK_SPEED = 0.3  # m/s; slower releases are ignored
MAX_FLICK_SPEED = 3.0  # m/s; shown as full power
PALM_LENGTH_M = 0.095  # wrist to middle knuckle; converts pixels to meters when world landmarks are missing
FLICK_COOLDOWN = 0.4  # seconds before the same hand can flick again

# Active hand lock: only one hand plays at a time.
LOST_TIMEOUT = 1.0  # seconds the active hand may go unseen before another hand can take over
MAX_JUMP = 2.0  # hand sizes the palm may move between frames and still count as the same hand


def palm_center(points: np.ndarray) -> np.ndarray:
    return points[list(PALM_CENTER)].mean(axis=0)


@dataclass
class Hand:
    handedness: str  # "Left" or "Right" from the player's point of view
    points: np.ndarray  # (21, 2) landmark positions in frame pixels
    frame_size: tuple[int, int]  # (width, height) of the frame the points belong to
    depth: np.ndarray | None = None  # (21,) MediaPipe z per landmark; smaller is closer to the camera
    world: np.ndarray | None = None  # (21, 3) real-size landmarks in meters, independent of camera distance

    @property
    def scale(self) -> float:
        return max(float(np.linalg.norm(self.points[MIDDLE_MCP] - self.points[WRIST])), 1.0)

    def thumb_distance(self, tip: int) -> float:
        """Distance between a fingertip and the thumb tip, in hand sizes."""
        return float(np.linalg.norm(self.points[tip] - self.points[THUMB_TIP])) / self.scale

    def motion_from(self, earlier: "Hand", landmark: int) -> np.ndarray:
        """How far a landmark moved since `earlier` in image pixels, ignoring whole-hand movement."""
        now = self.points[landmark] - palm_center(self.points)
        before = earlier.points[landmark] - palm_center(earlier.points)
        return now - before

    def metric_motion_from(self, earlier: "Hand", landmark: int) -> float:
        """How far a landmark moved since `earlier` across the camera plane, in meters,
        ignoring whole-hand movement."""
        if self.world is not None and earlier.world is not None:
            now = self.world[landmark, :2] - palm_center(self.world[:, :2])
            before = earlier.world[landmark, :2] - palm_center(earlier.world[:, :2])
            return float(np.linalg.norm(now - before))
        pixels = float(np.linalg.norm(self.motion_from(earlier, landmark)))
        return pixels * PALM_LENGTH_M / earlier.scale


@dataclass
class Flick:
    handedness: str
    finger: str  # "index", "middle" or "thumb"
    origin: np.ndarray  # flicking tip position (frame pixels) right before the release
    direction: np.ndarray  # unit vector in frame pixel space
    speed: float  # peak speed of the flicking tip relative to the palm, m/s
    power: float  # 0.0 - 1.0, speed scaled between MIN_FLICK_SPEED and MAX_FLICK_SPEED (for display)
    frame_size: tuple[int, int]
    timestamp: float
    held_hand: Hand  # the hand on the last frame the tips were held together
    tip: int  # landmark index of the flicking tip


@dataclass
class _PairState:
    """Contact state between the thumb tip and one fingertip."""

    held_since: float | None = None  # when the tips started touching
    # Frames from the last held one through the release, as (time, hand).
    trail: list[tuple[float, Hand]] = field(default_factory=list)

    @property
    def last_held_time(self) -> float:
        return self.trail[0][0] if self.trail else 0.0

    @property
    def charged(self) -> bool:
        return self.held_since is not None and self.last_held_time - self.held_since >= CHARGE_TIME


def _peak_speed(trail: list[tuple[float, Hand]], landmark: int) -> float:
    """Fastest frame-to-frame speed (m/s) of a landmark relative to the palm along the trail."""
    peak = 0.0
    for (t0, h0), (t1, h1) in zip(trail, trail[1:]):
        peak = max(peak, h1.metric_motion_from(h0, landmark) / max(t1 - t0, 1e-3))
    return peak


@dataclass
class FlickDetector:
    """Tracks one hand's thumb-finger contacts across frames and reports flicks."""

    pairs: dict[str, _PairState] = field(
        default_factory=lambda: {name: _PairState() for name in FLICK_FINGERS}
    )
    cooldown_until: float = 0.0

    def is_charged(self) -> bool:
        return any(state.charged for state in self.pairs.values())

    def update(self, hand: Hand, now: float) -> Flick | None:
        candidates: list[Flick] = []
        for name, tip in FLICK_FINGERS.items():
            state = self.pairs[name]
            distance = hand.thumb_distance(tip)

            if distance <= CHARGE_DISTANCE:
                if state.held_since is None:
                    state.held_since = now
                state.trail = [(now, hand)]
                continue

            if state.held_since is None:
                continue
            if now - state.last_held_time > RELEASE_WINDOW:
                state.held_since = None  # opened too slowly: not a flick
                continue
            state.trail.append((now, hand))
            if distance < RELEASE_DISTANCE:
                continue  # still between held and released; wait for the next frame

            was_charged = state.charged
            trail = state.trail
            state.held_since = None
            if not was_charged or now < self.cooldown_until:
                continue
            held = trail[0][1]

            # Which digit snapped away: the finger (forward flick) or the thumb (thumb flick)?
            finger_motion = hand.motion_from(held, tip)
            thumb_motion = hand.motion_from(held, THUMB_TIP)
            if np.linalg.norm(thumb_motion) > np.linalg.norm(finger_motion):
                digit, digit_tip, movement = "thumb", THUMB_TIP, thumb_motion
            else:
                digit, digit_tip, movement = name, tip, finger_motion

            length = float(np.linalg.norm(movement))
            speed = _peak_speed(trail, digit_tip)
            if length < 1.0 or speed < MIN_FLICK_SPEED:
                continue
            power = min((speed - MIN_FLICK_SPEED) / (MAX_FLICK_SPEED - MIN_FLICK_SPEED), 1.0)
            candidates.append(
                Flick(
                    handedness=hand.handedness,
                    finger=digit,
                    origin=held.points[digit_tip].copy(),
                    direction=movement / length,
                    speed=speed,
                    power=max(power, 0.0),
                    frame_size=hand.frame_size,
                    timestamp=now,
                    held_hand=held,
                    tip=digit_tip,
                )
            )

        if not candidates:
            return None
        self.cooldown_until = now + FLICK_COOLDOWN
        # If both pairs released at once (e.g. the whole hand opened), keep the faster one.
        return max(candidates, key=lambda flick: flick.speed)


class ActiveHand:
    """Picks the one hand that plays and follows it, ignoring every other hand.

    The first hand to appear becomes the active hand. It is followed frame to frame by position
    (MediaPipe gives hands no identity, and its left/right label can flicker), and released once it
    has been out of sight for LOST_TIMEOUT so the next hand to appear can take over.
    `release()` hands over the turn: the released hand is ignored until it leaves the camera view.
    """

    def __init__(self) -> None:
        self.retired: Hand | None = None  # hand released by release(), still being followed
        self.retired_seen = 0.0
        self.reset()

    def reset(self) -> None:
        self.last: Hand | None = None
        self.last_seen = 0.0
        self.detector = FlickDetector()
        self._votes: dict[str, int] = {}

    def release(self) -> None:
        if self.last is not None:
            self.retired, self.retired_seen = self.last, self.last_seen
        self.reset()

    @staticmethod
    def _nearest(hands: list[Hand], candidates: list[int], target: Hand) -> int | None:
        """The candidate closest to `target`, if it's close enough to be the same hand."""
        if not candidates:
            return None
        anchor = palm_center(target.points)
        distance = {i: float(np.linalg.norm(palm_center(hands[i].points) - anchor)) for i in candidates}
        index = min(candidates, key=distance.get)
        return index if distance[index] <= MAX_JUMP * target.scale else None

    def select(self, hands: list[Hand], now: float) -> int | None:
        """Index of the active hand among this frame's `hands`, or None if it isn't visible."""
        candidates = list(range(len(hands)))

        # Keep following a released hand so it can't grab the turn back until it leaves the view.
        if self.retired is not None and now - self.retired_seen > LOST_TIMEOUT:
            self.retired = None
        if self.retired is not None:
            index = self._nearest(hands, candidates, self.retired)
            if index is not None:
                self.retired, self.retired_seen = hands[index], now
                candidates.remove(index)

        if self.last is not None and now - self.last_seen > LOST_TIMEOUT:
            self.reset()
        if self.last is None:
            if not candidates:
                return None
            # Nobody is playing yet: take the new hand (the closest one if several appear at once).
            index = max(candidates, key=lambda i: hands[i].scale)
        else:
            index = self._nearest(hands, candidates, self.last)
            if index is None:
                return None  # only other hands are visible
        self.last, self.last_seen = hands[index], now
        self._votes[hands[index].handedness] = self._votes.get(hands[index].handedness, 0) + 1
        return index

    @property
    def handedness(self) -> str | None:
        """The active hand's left/right label by majority vote, so single-frame flips don't matter."""
        return max(self._votes, key=self._votes.get) if self._votes else None


class HandTracker:
    """Runs MediaPipe hand landmark detection on webcam frames in a background thread."""

    def __init__(self, webcam: Webcam, model_path: Path, num_hands: int = 2) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._webcam = webcam
        self._active = ActiveHand()
        self._release_requested = False
        self._hands: list[Hand] = []  # the active hand, if visible
        self._ignored: list[Hand] = []  # every other visible hand
        self._flicks: list[Flick] = []
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last_timestamp = 0.0
        try:
            while self._running:
                frame, timestamp = self._webcam.latest()
                if frame is None or timestamp <= last_timestamp:
                    time.sleep(0.003)
                    continue
                last_timestamp = timestamp
                hands = self._detect(frame, timestamp)
                with self._lock:
                    if self._release_requested:
                        self._release_requested = False
                        self._active.release()
                index = self._active.select(hands, timestamp)
                active = []
                flick = None
                if index is not None:
                    hand = replace(hands[index], handedness=self._active.handedness)
                    active = [hand]
                    flick = self._active.detector.update(hand, timestamp)
                with self._lock:
                    self._hands = active
                    self._ignored = [h for i, h in enumerate(hands) if i != index]
                    if flick is not None:
                        self._flicks.append(flick)
        finally:
            self._landmarker.close()

    def _detect(self, frame: np.ndarray, timestamp: float) -> list[Hand]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int(timestamp * 1000))
        height, width = frame.shape[:2]
        hands = []
        for landmarks, world, handedness in zip(
            result.hand_landmarks, result.hand_world_landmarks, result.handedness
        ):
            points = np.array([(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float32)
            depth = np.array([lm.z for lm in landmarks], dtype=np.float32)
            world_points = np.array([(lm.x, lm.y, lm.z) for lm in world], dtype=np.float32)
            hands.append(Hand(handedness[0].category_name, points, (width, height), depth, world_points))
        return hands

    def hands(self) -> list[Hand]:
        """The active (playing) hand as a one-item list, or empty while it isn't visible."""
        with self._lock:
            return list(self._hands)

    def ignored_hands(self) -> list[Hand]:
        """Visible hands other than the active one; they can't flick."""
        with self._lock:
            return list(self._ignored)

    def release(self) -> None:
        """Lets the next hand that appears take over (e.g. when the turn passes to the other player)."""
        with self._lock:
            self._release_requested = True

    def pop_flicks(self) -> list[Flick]:
        """Returns flicks detected since the last call."""
        with self._lock:
            flicks, self._flicks = self._flicks, []
            return flicks

    def is_charged(self) -> bool:
        return self._active.detector.is_charged()

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
