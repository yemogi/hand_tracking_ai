"""Hand pose estimation and flick (finger snap) detection.

A flick is detected per hand as:
  1. CHARGE  - the thumb tip and the index fingertip are pressed together for a moment.
  2. RELEASE - they snap apart within a short time window.
Whichever digit moved more relative to the palm is the one that flicked:
  - the index finger snapping out        -> an index flick
  - the thumb snapping out from under it -> a thumb flick (hits backward / sideways)
Only these two exist: middle-finger flicks were dropped because the middle fingertip is mostly
hidden behind the thumb and MediaPipe tracks it too poorly to tell a flick from noise.
The flick's direction and power come from how far and how fast that tip moved.
"""

import json
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from webcam import FrameRate, Webcam


# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
FLICK_FINGERS = {"index": INDEX_TIP}  # fingers paired with the thumb
PALM_CENTER = (0, 5, 9, 13, 17)
PLAYER_HAND = {"Left": "Right", "Right": "Left"}  # MediaPipe's label -> the player's actual hand
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

# Flick tuning. Distances are in "hand sizes" (wrist to middle-finger knuckle length),
# so they work the same whether the hand is near or far from the camera.
CHARGE_DISTANCE = 0.45  # fingertip within this distance of the thumb tip (in the image) counts as held
# The image distance alone is fooled when the tips only overlap on screen but are far apart in depth,
# so a charge only starts if the tips are also this close in 3D (MediaPipe world landmarks, same
# hand-size units). It is loose on purpose: in a flick pose the thumb presses on the fingernail, so the
# two tip landmarks stay 3-5 cm apart, and the 3D depth is noisy. Once held, only the image distance
# is used, so 3D noise can't break a charge.
CHARGE_DISTANCE_3D = 0.6
PALM_WIDTH_RATIO = 0.75  # index-to-pinky knuckle width / wrist-to-middle-knuckle length of a real hand
CHARGE_TIME = 0.12  # seconds the tips must be held together before a release counts as a flick
# Released once the tips are this far apart, in the image or in 3D, whichever is larger: a fully
# opened finger only ends up 0.6-0.9 hand sizes from the thumb tip, and less on screen when it snaps
# toward the camera.
RELEASE_DISTANCE = 0.65
# A gentle flick snaps the finger out only ~4 cm and stops short of RELEASE_DISTANCE (the tips end up
# 0.55-0.62 apart), so a release also counts once the tip has moved RELEASE_TRAVEL_M away from where it
# was held and then stopped: its last step is under SNAP_STOP_RATIO of its biggest one.
RELEASE_TRAVEL_M = 0.025
SNAP_STOP_RATIO = 0.3
RELEASE_WINDOW = 0.3  # seconds allowed between the last held frame and the released frame
# Flick speed is the flicking tip's peak speed relative to the palm, in real-world m/s
# (from MediaPipe's metric world landmarks, so it doesn't depend on camera distance).
# The camera (30 fps) catches a snap in a single frame, so the measured speed is really how far the tip
# got in one frame: far below the real fingertip speed and squeezed into a narrow range. Power is read
# on that measured scale. Measured at 30 fps (logs/flicks.jsonl): gentle flicks 1.15-1.3 m/s (~4 cm per
# frame), medium 1.4-1.75, hard 1.5-1.95 (5-6.5 cm per frame).
# Tune ZERO_POWER_SPEED and FULL_POWER_SPEED from the speeds the status panel lists after each flick:
#   ZERO_POWER_SPEED ~ what your gentlest flick measures, FULL_POWER_SPEED ~ what your hardest measures.
MIN_FLICK_SPEED = 0.25  # m/s measured; slower releases are not flicks at all
ZERO_POWER_SPEED = 1.05  # m/s measured; this slow or slower is the weakest hit
FULL_POWER_SPEED = 1.8  # m/s measured; this fast or faster is full power
# Speed alone overlaps between flick strengths (a gentle flick that still opens the finger all the way
# reads like a hard one), but how far the snap throws the finger open separates them well: the largest
# tip separation (hand sizes) during the release was 0.61-0.67 for gentle flicks, 0.73-0.92 for medium
# and 0.97-1.14 for hard ones. Power blends the two, mostly the opening.
ZERO_POWER_OPENING = 0.62  # hand sizes; this little or less is the weakest hit
FULL_POWER_OPENING = 1.0  # hand sizes; this much or more is full power
OPENING_WEIGHT = 0.7  # share of the power from the opening; the rest comes from the speed
POWER_CURVE = 1.0  # > 1 keeps soft flicks softer, < 1 makes medium flicks stronger
THUMB_FLICK_RATIO = 1.5  # the thumb must move this many times faster than the finger to count as a thumb flick
PALM_LENGTH_M = 0.095  # wrist to middle knuckle; converts pixels to meters when world landmarks are missing
FLICK_COOLDOWN = 0.4  # seconds before the same hand can flick again
# Direction is read from the start of the snap, when the fingertip actually strikes the stone,
# not from the end of the release when the finger has already curled up or swung sideways.
DIRECTION_DISTANCE = 0.35  # hand sizes the tip must move (relative to the palm) to read its direction
HELD_SMOOTHING = 3  # held frames averaged for the start position, to cancel landmark jitter
# Moving the whole hand fast while charged must not count as a flick: motion blur and tracking
# noise can pull the tips apart. A flick is the finger moving, not the hand.
# Moving the palm faster than MAX_PALM_SPEED cancels the charge (it has to be held still again for
# CHARGE_TIME), and a release only counts if the palm stayed slow for PALM_LOOKBACK before it.
# Shaking the hand back and forth briefly stops the palm at each turn while the fingers keep swinging,
# so looking only at the moment of release is not enough.
MAX_PALM_SPEED = 1.0  # m/s
PALM_SPEED_RATIO = 0.7  # the palm must also move slower than this fraction of the flicking tip
PALM_LOOKBACK = 0.15  # seconds before the last held frame that also count toward the palm speed
PALM_SPEED_SPAN = 0.07  # seconds; palm speed is measured over at least this long so landmark jitter
                        # between two close frames doesn't read as fast movement
MAX_FRAME_GAP = 0.12  # seconds; a longer tracking dropout (common during fast moves) cancels the charge
REJECTION_SHOW_TIME = 2.0  # seconds a rejected-flick reason stays available for the status panel
# Every release of a thumb-finger contact (counted or not) is appended here as one JSON line, with
# the per-frame movement behind its speed, so power can be tuned from real flicks.
FLICK_LOG = Path(__file__).resolve().parent.parent / "logs" / "flicks.jsonl"

# Slap: the open right hand swings fast toward the player's left, like slapping someone's cheek.
# It rotates the board. The camera image is mirrored, so the player's left is smaller x.
SLAP_HAND = "Right"
SLAP_DISTANCE = 1.5  # hand sizes the palm must travel sideways ...
SLAP_TIME = 0.4  # ... within this many seconds
SLAP_STRAIGHTNESS = 0.8  # vertical travel may be at most this fraction of the sideways travel (about 39 degrees)
# All five fingers (thumb included) must be stretched out; a half-closed hand never rotates the board.
SLAP_THUMB_GAP = 0.5  # hand sizes the thumb tip must be from the index tip (a pinch is not an open hand)
# Motion blur garbles the fingers mid-swing, so not every frame has to look open, but at least this
# fraction of the swing's frames must, so one lucky frame of a pinched hand can't trigger it.
SLAP_OPEN_RATIO = 0.7
# The thumb pressed on the index tip anywhere in the swing or this many seconds before it cancels the
# slap: the pinch shows clearly while the hand is still, before blur sets in.
SLAP_PINCH_LOOKBACK = 0.5
SLAP_MIN_FRAMES = 3  # frames the swing must be seen on, so a single tracking jump can't fake one
SLAP_MAX_STEP = 1.0  # hand sizes the palm may move between two frames of a swing; more is a tracking jump
SLAP_MAX_BACKTRACK = 0.3  # hand sizes the palm may drift back rightward mid-swing
SLAP_COOLDOWN = 1.2  # seconds before another slap counts
SLAP_PROGRESS_TIME = 2.0  # seconds the longest recent swing stays on the status panel
FINGER_JOINTS = ((6, 8), (10, 12), (14, 16), (18, 20))  # (PIP, tip) of the four fingers
THUMB_IP = 3
PINKY_MCP = 17

# Pointing: only the index finger stretched out, the middle, ring and pinky fingers curled. Moves a
# pointer over the whole screen to pick on-screen buttons.
INDEX_CHAIN = (5, 6, 7, 8)  # knuckle to tip
CURLED_FINGERS = FINGER_JOINTS[1:]  # middle, ring, pinky
INDEX_STRAIGHTNESS = 0.85  # knuckle-to-tip distance / summed bone lengths of a stretched index finger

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
        """Distance between a fingertip and the thumb tip in the image, in hand sizes."""
        return float(np.linalg.norm(self.points[tip] - self.points[THUMB_TIP])) / self.scale

    def thumb_distance_3d(self, tip: int) -> float | None:
        """Distance between a fingertip and the thumb tip in 3D, in hand sizes (None without world landmarks)."""
        if self.world is None:
            return None
        size = max(float(np.linalg.norm(self.world[MIDDLE_MCP] - self.world[WRIST])), 1e-4)
        return float(np.linalg.norm(self.world[tip] - self.world[THUMB_TIP])) / size

    def separation(self, tip: int) -> float:
        """How far a fingertip is from the thumb tip, in hand sizes: the larger of the image and 3D
        distances, so movement toward the camera counts too."""
        depth_aware = self.thumb_distance_3d(tip)
        flat = self.thumb_distance(tip)
        return flat if depth_aware is None else max(flat, depth_aware)

    def touching(self, tip: int, already_held: bool = False) -> bool:
        """True when a fingertip is pressed against the thumb tip."""
        if self.thumb_distance(tip) > CHARGE_DISTANCE:
            return False
        if already_held:
            return True
        depth_aware = self.thumb_distance_3d(tip)
        return depth_aware is None or depth_aware <= CHARGE_DISTANCE_3D

    @property
    def size_px(self) -> float:
        """Hand size (wrist to middle knuckle) in pixels, robust to the hand tilting toward the camera:
        the palm's length and width foreshorten in different directions, so take the larger estimate."""
        width = float(np.linalg.norm(self.points[5] - self.points[17])) / PALM_WIDTH_RATIO
        return max(self.scale, width)

    def motion_from(self, earlier: "Hand", landmark: int) -> np.ndarray:
        """How far a landmark moved since `earlier` in image pixels, ignoring whole-hand movement."""
        now = self.points[landmark] - palm_center(self.points)
        before = earlier.points[landmark] - palm_center(earlier.points)
        return now - before

    def metric_motion_from(self, earlier: "Hand", landmark: int) -> float:
        """How far a landmark moved since `earlier` in meters, ignoring whole-hand movement.
        Uses all three axes: a flick often snaps toward or away from the camera."""
        if self.world is not None and earlier.world is not None:
            now = self.world[landmark] - palm_center(self.world)
            before = earlier.world[landmark] - palm_center(earlier.world)
            return float(np.linalg.norm(now - before))
        pixels = float(np.linalg.norm(self.motion_from(earlier, landmark)))
        return pixels * PALM_LENGTH_M / earlier.scale


@dataclass
class Flick:
    handedness: str
    finger: str  # "index" or "thumb"
    origin: np.ndarray  # flicking tip position (frame pixels) right before the release
    direction: np.ndarray  # unit vector in frame pixel space
    speed: float  # peak speed of the flicking tip relative to the palm, m/s
    opening: float  # largest finger-thumb separation during the release, hand sizes
    power: float  # 0.0 - 1.0 from the opening and the speed (see OPENING_WEIGHT); drives the hit
    frame_size: tuple[int, int]
    timestamp: float
    held_hand: Hand  # the hand on the last frame the tips were held together
    tip: int  # landmark index of the flicking tip
    pair: int  # landmark index of the fingertip that was held against the thumb
    held_hands: list[Hand] = field(default_factory=list)  # last few held frames, oldest first
    release_hands: list[Hand] = field(default_factory=list)  # frames after the last held one, through the release


@dataclass
class _PairState:
    """Contact state between the thumb tip and one fingertip."""

    held_since: float | None = None  # when the tips started touching
    # Frames from the last held one through the release, as (time, hand).
    trail: list[tuple[float, Hand]] = field(default_factory=list)
    held: list[Hand] = field(default_factory=list)  # the last HELD_SMOOTHING held frames

    @property
    def last_held_time(self) -> float:
        return self.trail[0][0] if self.trail else 0.0

    @property
    def charged(self) -> bool:
        return self.held_since is not None and self.last_held_time - self.held_since >= CHARGE_TIME


def _relative(hand: Hand, landmark: int) -> np.ndarray:
    return hand.points[landmark] - palm_center(hand.points)


def _strike_direction(held: list[Hand], trail: list[tuple[float, Hand]], landmark: int) -> np.ndarray:
    """Palm-relative movement of a tip at the start of the snap (image pixels).

    Starts from the held position averaged over the last few held frames, and ends at the first
    frame the tip has moved DIRECTION_DISTANCE hand sizes (or the release frame if it never did).
    """
    start = np.mean([_relative(h, landmark) for h in held], axis=0)
    scale = held[-1].scale
    movement = np.zeros(2)
    for _, hand in trail[1:]:
        movement = _relative(hand, landmark) - start
        if np.linalg.norm(movement) >= DIRECTION_DISTANCE * scale:
            break
    return movement


def _palm_speed(history: list[tuple[float, np.ndarray, float]], since: float) -> float:
    """Fastest speed (m/s) of the palm center over spans of PALM_SPEED_SPAN ending after `since`.
    `history` holds (time, palm center in pixels, hand size in pixels)."""
    peak = 0.0
    start = 0
    for end in range(1, len(history)):
        t1, p1, s1 = history[end]
        while start + 1 < end and t1 - history[start + 1][0] >= PALM_SPEED_SPAN:
            start += 1
        t0, p0, s0 = history[start]
        if t1 < since:
            continue
        meters = float(np.linalg.norm(p1 - p0)) * PALM_LENGTH_M / ((s0 + s1) / 2)
        peak = max(peak, meters / max(t1 - t0, 1e-3))
    return peak


def log_flick_event(record: dict) -> None:
    """Appends one record to FLICK_LOG; logging problems never stop the game."""
    try:
        FLICK_LOG.parent.mkdir(exist_ok=True)
        with FLICK_LOG.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _trail_record(trail: list[tuple[float, Hand]], tip: int) -> dict:
    """Per-frame details of a release for the flick log."""
    return {
        "dt_ms": [round((t1 - t0) * 1000, 1) for (t0, _), (t1, _) in zip(trail, trail[1:])],
        "tip_step_mm": [round(h1.metric_motion_from(h0, tip) * 1000, 1) for (_, h0), (_, h1) in zip(trail, trail[1:])],
        "thumb_step_mm": [
            round(h1.metric_motion_from(h0, THUMB_TIP) * 1000, 1) for (_, h0), (_, h1) in zip(trail, trail[1:])
        ],
        "separation": [round(h.separation(tip), 2) for _, h in trail],
    }


def _peak_speed(trail: list[tuple[float, Hand]], landmark: int, frame_time: float | None = None) -> float:
    """Fastest frame-to-frame speed (m/s) of a landmark relative to the palm along the trail.

    A snap is over within one camera frame, so when tracking skipped a frame the tip still made the
    whole move in one frame's time, not two: steps are timed at most `frame_time` (when given)."""
    peak = 0.0
    for (t0, h0), (t1, h1) in zip(trail, trail[1:]):
        dt = t1 - t0 if frame_time is None else min(t1 - t0, frame_time)
        peak = max(peak, h1.metric_motion_from(h0, landmark) / max(dt, 1e-3))
    return peak


def _snapped_and_stopped(trail: list[tuple[float, Hand]], landmark: int) -> bool:
    """True once a tip has moved RELEASE_TRAVEL_M from its held position and then come to a stop."""
    if len(trail) < 3:
        return False
    held, now = trail[0][1], trail[-1][1]
    if now.metric_motion_from(held, landmark) < RELEASE_TRAVEL_M:
        return False
    steps = [h1.metric_motion_from(h0, landmark) for (_, h0), (_, h1) in zip(trail, trail[1:])]
    return steps[-1] < SNAP_STOP_RATIO * max(steps)


@dataclass
class FlickDetector:
    """Tracks one hand's thumb-finger contacts across frames and reports flicks."""

    pairs: dict[str, _PairState] = field(
        default_factory=lambda: {name: _PairState() for name in FLICK_FINGERS}
    )
    cooldown_until: float = 0.0
    # Recent palm positions as (time, palm center px, hand size px), to tell flicks from hand moves.
    palm_history: list[tuple[float, np.ndarray, float]] = field(default_factory=list)
    rejection: tuple[float, str] | None = None  # (time, reason) of the last charged release that didn't count

    def is_charged(self) -> bool:
        return any(state.charged for state in self.pairs.values())

    @property
    def frame_time(self) -> float | None:
        """Typical time between tracked frames, from the recent palm history."""
        times = [entry[0] for entry in self.palm_history]
        if len(times) < 4:
            return None
        return float(np.median(np.diff(times)))

    def _reject(self, now: float, reason: str, trail: list[tuple[float, Hand]] | None = None, tip: int = INDEX_TIP) -> None:
        self.rejection = (now, reason)
        record = {"time": round(now, 3), "result": "rejected", "reason": reason}
        if trail:
            record.update(_trail_record(trail, tip))
        log_flick_event(record)

    def _cancel_charges(self, now: float, reason: str) -> None:
        for state in self.pairs.values():
            if state.charged:
                self._reject(now, reason)
            state.held_since = None

    def update(self, hand: Hand, now: float) -> Flick | None:
        candidates: list[Flick] = []
        if self.palm_history and now - self.palm_history[-1][0] > MAX_FRAME_GAP:
            # The hand was lost for a while (fast moves blur it out): nothing seen can be trusted.
            self.palm_history = []
            self._cancel_charges(now, "hand tracking lost")
        self.palm_history.append((now, palm_center(hand.points), hand.size_px))
        keep_after = now - RELEASE_WINDOW - PALM_LOOKBACK - 0.1
        self.palm_history = [entry for entry in self.palm_history if entry[0] >= keep_after]
        hand_moving = _palm_speed(self.palm_history, now) > MAX_PALM_SPEED
        for name, tip in FLICK_FINGERS.items():
            state = self.pairs[name]
            distance = hand.separation(tip)

            if hand.touching(tip, already_held=state.held_since is not None):
                if hand_moving and state.charged:
                    self._reject(now, f"{name}: charge reset - hold the hand still")
                if state.held_since is None or hand_moving:
                    state.held_since = now  # (re)start charging; moving the hand restarts it
                    state.held = []
                state.trail = [(now, hand)]
                state.held = (state.held + [hand])[-HELD_SMOOTHING:]
                continue

            if state.held_since is None:
                continue
            if hand_moving:
                if state.charged:
                    self._reject(now, f"{name}: hand was moving")
                state.held_since = None
                continue
            if now - state.last_held_time > RELEASE_WINDOW:
                if state.charged:
                    self._reject(now, f"{name}: opened too slowly", state.trail + [(now, hand)], tip)
                state.held_since = None  # opened too slowly: not a flick
                continue
            state.trail.append((now, hand))
            stopped = any(_snapped_and_stopped(state.trail, landmark) for landmark in (tip, THUMB_TIP))
            if distance < RELEASE_DISTANCE and not stopped:
                continue  # still between held and released; wait for the next frame

            was_charged = state.charged
            trail = state.trail
            held_for = state.last_held_time - state.held_since
            state.held_since = None
            if not was_charged:
                log_flick_event({
                    "time": round(now, 3), "result": "ignored",
                    "reason": f"{name}: not charged (held {held_for:.2f} s)",
                    **_trail_record(trail, tip),
                })
                continue
            if now < self.cooldown_until:
                self._reject(now, f"{name}: too soon after the last flick")
                continue
            held = trail[0][1]

            # Which digit snapped away: the finger (forward flick) or the thumb (thumb flick)? The thumb
            # also springs back when a finger snaps off it, so it has to be clearly faster to count.
            frame_time = self.frame_time
            if _peak_speed(trail, THUMB_TIP, frame_time) > THUMB_FLICK_RATIO * _peak_speed(trail, tip, frame_time):
                digit, digit_tip = "thumb", THUMB_TIP
            else:
                digit, digit_tip = name, tip
            movement = _strike_direction(state.held, trail, digit_tip)

            length = float(np.linalg.norm(movement))
            speed = _peak_speed(trail, digit_tip, frame_time)
            if length < 1.0 or speed < MIN_FLICK_SPEED:
                self._reject(now, f"{name}: too weak ({speed:.2f} m/s)", trail, digit_tip)
                continue
            palm_speed = _palm_speed(self.palm_history, state.last_held_time - PALM_LOOKBACK)
            if palm_speed > MAX_PALM_SPEED or palm_speed > PALM_SPEED_RATIO * speed:
                self._reject(now, f"{name}: hand was moving ({palm_speed:.2f} m/s)", trail, digit_tip)
                continue
            opening = max(h.separation(tip) for _, h in trail)
            speed_power = float(np.clip((speed - ZERO_POWER_SPEED) / (FULL_POWER_SPEED - ZERO_POWER_SPEED), 0.0, 1.0))
            opening_power = float(
                np.clip((opening - ZERO_POWER_OPENING) / (FULL_POWER_OPENING - ZERO_POWER_OPENING), 0.0, 1.0)
            )
            power = (OPENING_WEIGHT * opening_power + (1 - OPENING_WEIGHT) * speed_power) ** POWER_CURVE
            log_flick_event({
                "time": round(now, 3), "result": "flick", "finger": digit, "speed": round(speed, 3),
                "opening": round(opening, 3), "power": round(power, 3), "palm_speed": round(palm_speed, 3), **_trail_record(trail, digit_tip),
            })
            candidates.append(
                Flick(
                    handedness=hand.handedness,
                    finger=digit,
                    origin=held.points[digit_tip].copy(),
                    direction=movement / length,
                    speed=speed,
                    opening=opening,
                    power=max(power, 0.0),
                    frame_size=hand.frame_size,
                    timestamp=now,
                    held_hand=held,
                    tip=digit_tip,
                    pair=tip,
                    held_hands=list(state.held),
                    release_hands=[h for _, h in trail[1:]],
                )
            )

        if not candidates:
            return None
        self.cooldown_until = now + FLICK_COOLDOWN
        return max(candidates, key=lambda flick: flick.speed)


def is_open(hand: Hand) -> bool:
    """True when all five fingers are stretched out: each finger tip farther from the wrist than its
    middle joint, and the thumb tip farther from the pinky knuckle than the thumb's own joint (a thumb
    folded across the palm brings its tip toward the pinky), and the thumb tip well away from the
    index tip (pressing them together is the flick pose, not an open hand)."""
    p = hand.points
    wrist = p[WRIST]
    fingers = all(np.linalg.norm(p[tip] - wrist) > np.linalg.norm(p[pip] - wrist) for pip, tip in FINGER_JOINTS)
    thumb = np.linalg.norm(p[THUMB_TIP] - p[PINKY_MCP]) > np.linalg.norm(p[THUMB_IP] - p[PINKY_MCP])
    apart = hand.separation(INDEX_TIP) > SLAP_THUMB_GAP
    return bool(fingers and thumb and apart)


def is_pointing(hand: Hand) -> bool:
    """True when only the index finger is stretched out and the middle, ring and pinky fingers are
    curled. Read in 3D (world landmarks) when available, so it works whatever way the hand faces."""
    points = hand.points if hand.world is None else hand.world
    wrist = points[WRIST]

    def reach(landmark: int) -> float:
        return float(np.linalg.norm(points[landmark] - wrist))

    bones = sum(float(np.linalg.norm(points[b] - points[a])) for a, b in zip(INDEX_CHAIN, INDEX_CHAIN[1:]))
    span = float(np.linalg.norm(points[INDEX_TIP] - points[INDEX_CHAIN[0]]))
    index_out = span >= INDEX_STRAIGHTNESS * bones and reach(INDEX_TIP) > reach(INDEX_CHAIN[1])
    curled = all(reach(tip) < reach(pip) for pip, tip in CURLED_FINGERS)
    return index_out and curled and not hand.touching(INDEX_TIP)


@dataclass
class Slap:
    timestamp: float
    speed: float  # average palm speed over the swing, m/s


@dataclass
class SlapDetector:
    """Spots a slap: the open hand sweeping SLAP_DISTANCE toward the player's left within SLAP_TIME."""

    # Recent frames as (time, palm center px, hand size px, open hand).
    history: list[tuple[float, np.ndarray, float, bool]] = field(default_factory=list)
    cooldown_until: float = 0.0
    # (time, hand sizes) of the longest leftward swing lately, so the player can see how close they got.
    progress: tuple[float, float] | None = None
    last_pinch_time: float = -1e9  # when the thumb was last seen pressed on the index tip

    @property
    def last_position(self) -> np.ndarray | None:
        return self.history[-1][1] if self.history else None

    def update(self, hand: Hand, now: float) -> Slap | None:
        # Tracking often drops frames during a fast swing; the window is kept by time, not frame
        # count, so the swing still counts from whatever frames were seen.
        center = palm_center(hand.points)
        if self.history:
            # A big jump since the last frame means tracking lost the hand or swapped to another one
            # (a mislabeled left hand, a hand entering the view); nothing before it belongs to this swing.
            _, last, last_size, _ = self.history[-1]
            if np.linalg.norm(center - last) > SLAP_MAX_STEP * min(last_size, hand.size_px):
                self.history = []
        if hand.touching(INDEX_TIP):
            self.last_pinch_time = now
        self.history.append((now, center, hand.size_px, is_open(hand)))
        self.history = [entry for entry in self.history if now - entry[0] <= SLAP_TIME]
        if now < self.cooldown_until:
            return None

        _, end, end_size, _ = self.history[-1]
        for index, (start_time, start, start_size, _) in enumerate(self.history[:-1]):
            size = min(start_size, end_size)  # a blurred frame can make the hand look bigger
            dx, dy = end - start
            if -dx <= 0 or abs(dy) > SLAP_STRAIGHTNESS * -dx:
                continue
            swing = self.history[index:]
            if len(swing) < SLAP_MIN_FRAMES:
                continue
            # The palm must keep heading left; a wobble back and forth is not a swing.
            xs = [entry[1][0] for entry in swing]
            if max(b - a for a, b in zip(xs, xs[1:])) > SLAP_MAX_BACKTRACK * size:
                continue
            travel = -dx / size
            if self.progress is None or now - self.progress[0] > SLAP_PROGRESS_TIME or travel > self.progress[1]:
                self.progress = (now, travel)
            if travel < SLAP_DISTANCE:
                continue
            if sum(entry[3] for entry in swing) < SLAP_OPEN_RATIO * len(swing):
                continue
            if self.last_pinch_time >= start_time - SLAP_PINCH_LOOKBACK:
                continue
            self.history = []
            self.cooldown_until = now + SLAP_COOLDOWN
            meters = -dx * PALM_LENGTH_M / size
            return Slap(now, meters / max(now - start_time, 1e-3))
        return None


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
        self._slaps: list[Slap] = []
        # Slaps are watched on every right hand in view, not just the active one: a slap moves the hand
        # too far between frames for the active-hand lock (MAX_JUMP) to keep following it.
        self._slap_detector = SlapDetector()
        self._lock = threading.Lock()
        self._frame_rate = FrameRate()
        self.recent_speeds: list[float] = []  # measured speeds of the last few flicks, for tuning power
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last_timestamp = 0.0
        last_shape = None
        try:
            while self._running:
                frame, timestamp = self._webcam.latest()
                if frame is None or timestamp <= last_timestamp:
                    time.sleep(0.003)
                    continue
                last_timestamp = timestamp
                if last_shape is not None and frame.shape != last_shape:
                    self._active = ActiveHand()
                    self._slap_detector = SlapDetector()
                last_shape = frame.shape
                hands = self._detect(frame, timestamp)
                with self._lock:
                    if self._release_requested:
                        self._release_requested = False
                        self._active.release()
                index = self._active.select(hands, timestamp)
                active = []
                flick = None
                slap = None
                if index is not None:
                    hand = replace(hands[index], handedness=self._active.handedness)
                    active = [hand]
                    flick = self._active.detector.update(hand, timestamp)
                slap_hand = self._slap_hand(hands)
                if slap_hand is not None:
                    slap = self._slap_detector.update(slap_hand, timestamp)
                with self._lock:
                    self._hands = active
                    self._ignored = [h for i, h in enumerate(hands) if i != index]
                    if flick is not None:
                        self._flicks.append(flick)
                        self.recent_speeds = (self.recent_speeds + [flick.speed])[-6:]
                    if slap is not None:
                        self._slaps.append(slap)
                self._frame_rate.record(time.perf_counter())
        finally:
            self._landmarker.close()

    @property
    def fps(self) -> int:
        return self._frame_rate.fps

    def _slap_hand(self, hands: list[Hand]) -> Hand | None:
        """The right hand to watch for a slap: the one closest to where it was last seen."""
        right = [hand for hand in hands if hand.handedness == SLAP_HAND]
        if not right:
            return None
        last = self._slap_detector.last_position
        if last is None:
            return max(right, key=lambda hand: hand.scale)
        return min(right, key=lambda hand: float(np.linalg.norm(palm_center(hand.points) - last)))

    def slap_progress(self, now: float) -> float | None:
        """Longest recent leftward swing of the right hand, in hand sizes (SLAP_DISTANCE triggers)."""
        progress = self._slap_detector.progress
        if progress is None or now - progress[0] > SLAP_PROGRESS_TIME:
            return None
        return progress[1]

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
            # MediaPipe labels hands as if the image were unmirrored, so on our mirrored frames its
            # "Left" is the player's right hand. Swap it to the player's point of view.
            label = PLAYER_HAND.get(handedness[0].category_name, handedness[0].category_name)
            hands.append(Hand(label, points, (width, height), depth, world_points))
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

    def pop_slaps(self) -> list[Slap]:
        """Returns slaps (board rotation gestures) detected since the last call."""
        with self._lock:
            slaps, self._slaps = self._slaps, []
            return slaps

    def is_charged(self) -> bool:
        return self._active.detector.is_charged()

    def last_rejection(self, now: float) -> str | None:
        """Why the last charged release didn't count as a flick, if it happened recently."""
        rejection = self._active.detector.rejection
        if rejection is None or now - rejection[0] > REJECTION_SHOW_TIME:
            return None
        return rejection[1]

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
