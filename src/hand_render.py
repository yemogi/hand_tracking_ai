"""Draws a tracked hand as a cute cartoon hand at a fixed on-screen size."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pygame

from hand_tracking import CHARGE_DISTANCE, FLICK_FINGERS, MIDDLE_MCP, THUMB_TIP, WRIST, Hand, palm_center


SUPERSAMPLE = 2  # draw at 2x and scale down for smooth edges

OUTLINE = (92, 52, 52)
SKIN = (255, 206, 165)
SKIN_SHADOW = (236, 170, 132)
SKIN_DEEP = (220, 150, 116)  # shaded underside of fingers and the far edge of the palm
SKIN_LIGHT = (255, 226, 196)  # lit ridge along each finger
CREASE = (214, 140, 110)  # knuckle creases
PALM_SKIN = (255, 218, 186)
PALM_PAD = (255, 207, 188)  # soft, close to PALM_SKIN so the pads read as gentle swells
PALM_LINE = (232, 162, 140)
BLUSH = (255, 170, 160)
GLOSS = (255, 243, 230)
KNUCKLE = (255, 228, 202)  # shine on the back-of-hand knuckles
NAIL = (255, 232, 226)
NAIL_EDGE = (232, 170, 160)
NAIL_MOON = (255, 246, 242)
CUFF = (250, 249, 255)
CUFF_SHADOW = (214, 218, 236)
DOT = (255, 255, 255)
STAR = (255, 222, 89)
DROP_SHADOW = (0, 0, 0, 60)

LIGHT_DIR = np.array([-0.6, -0.8])  # light comes from the upper left
OUTLINE_WIDTH = 0.025  # all sizes below are in hand sizes (wrist to middle knuckle)
SHADOW_OFFSET = np.array([0.08, 0.14])

PALM = (0, 1, 5, 9, 13, 17)
PALM_ROUNDING = 0.08
FINGER_LENGTH = 0.84  # shorter, stubbier fingers read as cuter
CONTACT_RANGE = 0.7  # thumb-fingertip distance (hand sizes) below which the drawn tips are kept together
NAIL_MIN_STRAIGHTNESS = 0.5  # a finger bent more than this (cosine between first and last segment) hides its nail
# Landmark chains (base to tip) and joint radii.
FINGERS = {
    "thumb": ((1, 2, 3, 4), (0.1, 0.092, 0.085, 0.082)),
    "index": ((5, 6, 7, 8), (0.068, 0.065, 0.062, 0.061)),
    "middle": ((9, 10, 11, 12), (0.07, 0.067, 0.064, 0.063)),
    "ring": ((13, 14, 15, 16), (0.066, 0.063, 0.06, 0.059)),
    "pinky": ((17, 18, 19, 20), (0.058, 0.055, 0.053, 0.052)),
}
SLEEVE_RADIUS = 0.3
SLEEVE_LENGTH = 1.6


# Pose cleanup for drawing. MediaPipe guesses fingers it can't see (fingers overlapping each other or
# hidden behind the thumb), and those guesses jump around and stretch or squash the bones.
SMOOTH_MIN_CUTOFF = 1.2  # Hz; One Euro filter: lower = steadier when the hand is still
SMOOTH_BETA = 0.6  # how quickly the filter lets fast movement through (per hand size per second)
SMOOTH_D_CUTOFF = 1.0  # Hz; smoothing of the speed estimate itself
BONE_LEARN_RATE = 0.03  # how fast each bone's usual 3D length adapts
BONE_STRETCH = 0.12  # a bone may differ this much (fraction) from its usual length before it's clamped
HOLD_DEVIATION = 0.3  # a finger with a bone off by more than this is a bad guess: keep its last good shape
HOLD_FRAMES = 20  # but only for this many frames in a row, then trust the tracker again
FINGER_CHAINS = {name: chain for name, (chain, _) in FINGERS.items()}
BONES = [(chain[i], chain[i + 1]) for chain in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                                                 (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)) for i in range(4)]


class _OneEuro:
    """One Euro filter over an array: smooths jitter when still, follows quickly when moving."""

    def __init__(self) -> None:
        self.value: np.ndarray | None = None
        self.speed: np.ndarray | None = None
        self.time = 0.0

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: np.ndarray, now: float, unit: float) -> np.ndarray:
        if self.value is None or now - self.time > 0.5:
            self.value, self.speed, self.time = value.copy(), np.zeros_like(value), now
            return value
        dt = max(now - self.time, 1e-3)
        self.time = now
        speed = (value - self.value) / dt
        a = self._alpha(SMOOTH_D_CUTOFF, dt)
        self.speed = self.speed + a * (speed - self.speed)
        magnitude = np.linalg.norm(self.speed, axis=-1, keepdims=True) / unit
        a = self._alpha(SMOOTH_MIN_CUTOFF + SMOOTH_BETA * magnitude, dt)
        self.value = self.value + a * (value - self.value)
        return self.value


class PoseCleaner:
    """Steadies the drawn hand: keeps each bone near its usual 3D length and smooths jitter.

    `clean()` fixes bone lengths only (used for the flick path, which must not lag), `__call__`
    also smooths over time (used for the hand drawn every frame)."""

    def __init__(self) -> None:
        self.bones: np.ndarray | None = None  # usual 3D length of each bone (meters)
        self.samples = 0
        self.good_shape: dict[str, np.ndarray] = {}  # last plausible joints per finger, palm-local
        self.held_frames: dict[str, int] = {}
        self._points = _OneEuro()
        self._world = _OneEuro()
        self._depth = _OneEuro()
        self._last: tuple[Hand, Hand] | None = None

    def reset(self) -> None:
        self.__init__()

    @staticmethod
    def _palm_frame(world: np.ndarray) -> np.ndarray | None:
        """3x3 rotation whose columns are the palm's axes, so a finger shape can follow the hand."""
        across = world[5] - world[17]
        up = world[MIDDLE_MCP] - world[WRIST]
        normal = np.cross(across, up)
        if np.linalg.norm(across) < 1e-6 or np.linalg.norm(normal) < 1e-9:
            return None
        across = across / np.linalg.norm(across)
        normal = normal / np.linalg.norm(normal)
        return np.column_stack([across, np.cross(normal, across), normal])

    def _fix_bones(self, world: np.ndarray, learn: bool, hold: bool = True) -> np.ndarray:
        lengths = np.array([np.linalg.norm(world[b] - world[a]) for a, b in BONES])
        if self.bones is None:
            self.bones = lengths
        deviation = np.abs(lengths / np.maximum(self.bones, 1e-6) - 1)
        if learn:
            # A plain average over the first frames, then a slow running average of plausible bones only.
            self.samples += 1
            rate = np.where(deviation <= HOLD_DEVIATION, max(BONE_LEARN_RATE, 1 / self.samples), 0.0)
            if self.samples <= 3:
                rate[:] = 1 / self.samples
            self.bones = self.bones + rate * (lengths - self.bones)
        fixed = world.copy()
        for (a, b), usual in zip(BONES, self.bones):
            bone = world[b] - world[a]
            length = float(np.linalg.norm(bone))
            wanted = float(np.clip(length, usual * (1 - BONE_STRETCH), usual * (1 + BONE_STRETCH)))
            direction = bone / length if length > 1e-6 else np.zeros(3)
            fixed[b] = fixed[a] + direction * wanted  # rebuilt from the base, so the fix carries to the tip

        # Fingers MediaPipe clearly guessed wrong (hidden behind others) keep their last good shape.
        frame = self._palm_frame(fixed) if hold else None
        if frame is None:
            return fixed
        for finger, chain in FINGER_CHAINS.items():
            bones = [BONES.index((chain[i], chain[i + 1])) for i in range(3)]
            base = fixed[chain[0]]
            plausible = bool((deviation[bones] <= HOLD_DEVIATION).all())
            held = self.held_frames.get(finger, 0)
            if not plausible and finger in self.good_shape and held < HOLD_FRAMES:
                fixed[list(chain[1:])] = base + self.good_shape[finger] @ frame.T
                if learn:
                    self.held_frames[finger] = held + 1
            elif learn:
                self.good_shape[finger] = (fixed[list(chain[1:])] - base) @ frame
                self.held_frames[finger] = 0
        return fixed

    def clean(self, hand: Hand) -> Hand:
        """Bone lengths fixed, but no smoothing and no held fingers: a snapping finger blurs and its
        bones look wrong, yet its tip still has to follow the real movement for the hit test."""
        if hand.world is None:
            return hand
        return replace(hand, world=self._fix_bones(hand.world.astype(float), learn=False, hold=False))

    def __call__(self, hand: Hand, now: float) -> Hand:
        if self._last is not None and self._last[0] is hand:
            return self._last[1]  # same camera frame as last time
        if hand.world is None:
            cleaned = hand
        else:
            world = self._fix_bones(hand.world.astype(float), learn=True)
            length = max(float(np.linalg.norm(world[MIDDLE_MCP] - world[WRIST])), 1e-4)
            cleaned = replace(
                hand,
                points=self._points(hand.points.astype(float), now, hand.size_px).astype(np.float32),
                world=self._world(world, now, length),
                depth=self._depth(hand.depth, now, 0.1) if hand.depth is not None else None,
            )
        self._last = (hand, cleaned)
        return cleaned


def fixed_size_pose(hand: Hand, size: float) -> np.ndarray:
    """The hand's shape at a constant size, as (21, 2) offsets from the palm center.

    Uses MediaPipe's world landmarks (real-size 3D) so the shape doesn't grow or shrink as the hand
    moves toward or away from the camera, rotated to match the hand's orientation in the image.
    """
    image = hand.points.astype(float)
    image = image - palm_center(image)
    if hand.world is not None:
        length = max(float(np.linalg.norm(hand.world[MIDDLE_MCP] - hand.world[WRIST])), 1e-4)
        shape = hand.world[:, :2].astype(float) * (size / length)
        shape = shape - palm_center(shape)
        # Best-fit rotation (no mirroring) from the world shape onto the image shape.
        u, _, vt = np.linalg.svd(shape.T @ image)
        d = np.sign(np.linalg.det(u @ vt)) or 1.0
        shape = shape @ (u @ np.diag([1.0, d]) @ vt)
    else:
        shape = image * (size / hand.scale)

    # Stubby cartoon proportions: pull each finger joint toward the finger's base.
    for chain, _ in FINGERS.values():
        base = shape[chain[0]].copy()
        for joint in chain[1:]:
            shape[joint] = base + (shape[joint] - base) * FINGER_LENGTH
    _keep_contact(hand, shape, size)
    return shape


def _keep_contact(hand: Hand, shape: np.ndarray, size: float) -> None:
    """Shortening each finger toward its own base pulls a thumb and fingertip that touch apart
    (the thumb and middle finger grow from far apart, so they separate the most). Moves the
    pair's tips back together, matching how they sit in the camera image."""
    tip = min(FLICK_FINGERS.values(), key=hand.thumb_distance)
    closeness = hand.thumb_distance(tip)
    weight = float(np.clip((CONTACT_RANGE - closeness) / (CONTACT_RANGE - CHARGE_DISTANCE), 0.0, 1.0))
    if weight <= 0:
        return
    wanted = (hand.points[tip] - hand.points[THUMB_TIP]) * (size / hand.size_px)
    fix = (wanted - (shape[tip] - shape[THUMB_TIP])) * weight
    # Move both tips halfway, and the joint behind each a quarter, so the fingers bend smoothly.
    shape[tip] += fix / 2
    shape[tip - 1] += fix / 4
    shape[THUMB_TIP] -= fix / 2
    shape[THUMB_TIP - 1] -= fix / 4
    _curl_finger(hand, shape, size, tip, weight)


def _curl_finger(hand: Hand, shape: np.ndarray, size: float, tip: int, weight: float) -> None:
    """Redraws the finger pressed against the thumb as a smooth curl from its knuckle to its tip.

    That finger is the one hidden behind the thumb, where MediaPipe's joint guesses are worst; the
    tip position is reliable enough, so the joints in between are laid on a circular arc."""
    chain = (tip - 3, tip - 2, tip - 1, tip)
    if hand.world is not None:
        length = max(float(np.linalg.norm(hand.world[MIDDLE_MCP] - hand.world[WRIST])), 1e-4)
        bones = [float(np.linalg.norm(hand.world[b] - hand.world[a])) * size / length * FINGER_LENGTH
                 for a, b in zip(chain, chain[1:])]
    else:
        bones = [float(np.linalg.norm(shape[b] - shape[a])) for a, b in zip(chain, chain[1:])]
    base, end = shape[chain[0]].copy(), shape[tip].copy()
    chord = end - base
    c = float(np.linalg.norm(chord))
    total = sum(bones)
    if c < 1e-3 or total <= c * 1.001:
        return  # nearly straight: nothing to fix
    # Half-angle of the arc: arc length / chord = theta / sin(theta), solved by bisection.
    ratio = total / c
    lo, hi = 1e-4, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid / math.sin(mid) < ratio else (lo, mid)
    theta = (lo + hi) / 2
    radius = c / (2 * math.sin(theta))
    normal = np.array([-chord[1], chord[0]]) / c
    middle = (base + end) / 2
    if float(normal @ (middle - palm_center(shape))) < 0:
        normal = -normal  # the knuckles bulge away from the palm
    center = middle - normal * radius * math.cos(theta)
    start = math.atan2(*(base - center)[::-1])
    finish = math.atan2(*(end - center)[::-1])
    turn = (finish - start + math.pi) % (2 * math.pi) - math.pi
    sign = math.copysign(1.0, turn) if theta < math.pi / 2 else -math.copysign(1.0, turn)
    travelled = 0.0
    for joint, bone in zip(chain[1:-1], bones):
        travelled += bone
        angle = start + sign * 2 * theta * travelled / total
        arc_point = center + radius * np.array([math.cos(angle), math.sin(angle)])
        shape[joint] += (arc_point - shape[joint]) * weight


def _capsule(surface: pygame.Surface, color, a: np.ndarray, b: np.ndarray, ra: float, rb: float,
             cap_a: bool = True) -> None:
    """Filled tapered capsule from a (radius ra) to b (radius rb)."""
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length > 1e-3:
        normal = np.array([-direction[1], direction[0]]) / length
        pygame.draw.polygon(surface, color, [a + normal * ra, b + normal * rb, b - normal * rb, a - normal * ra])
    if cap_a:
        pygame.draw.circle(surface, color, a, ra)
    pygame.draw.circle(surface, color, b, rb)


def _rounded_polygon(surface: pygame.Surface, color, points: list[np.ndarray], radius: float) -> None:
    pygame.draw.polygon(surface, color, points)
    for i, point in enumerate(points):
        _capsule(surface, color, point, points[(i + 1) % len(points)], radius, radius)


_ELLIPSE_ANGLES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _ellipse(center: np.ndarray, axis: np.ndarray, length: float, width: float, steps: int = 20) -> np.ndarray:
    if steps not in _ELLIPSE_ANGLES:
        t = np.linspace(0, 2 * math.pi, steps, endpoint=False)
        _ELLIPSE_ANGLES[steps] = (np.cos(t)[:, None], np.sin(t)[:, None])
    cos, sin = _ELLIPSE_ANGLES[steps]
    normal = np.array([-axis[1], axis[0]])
    return center + cos * (axis * length / 2) + sin * (normal * width / 2)


def _star(center: np.ndarray, outer: float, inner: float, angle: float) -> list[np.ndarray]:
    points = []
    for i in range(10):
        radius = outer if i % 2 == 0 else inner
        a = angle + i * math.pi / 5
        points.append(center + np.array([math.cos(a), math.sin(a)]) * radius)
    return points


def _unit(v: np.ndarray, fallback=(0.0, -1.0)) -> np.ndarray:
    length = float(np.linalg.norm(v))
    return v / length if length > 1e-3 else np.array(fallback)


class _Finger:
    def __init__(self, points: np.ndarray, indices, radii, scale: float) -> None:
        self.joints = [points[i].astype(float) for i in indices]
        self.radii = [r * scale for r in radii]
        # Pull the tip circle back so the rounded end lands on the fingertip landmark.
        self.tip_dir = _unit(self.joints[-1] - self.joints[-2])
        self.joints[-1] = self.joints[-1] - self.tip_dir * self.radii[-1] * 0.6

    def draw(self, surface: pygame.Surface, color, grow: float = 0.0, shrink: float = 1.0,
             offset: np.ndarray | None = None, base_cap: bool = True) -> None:
        shift = offset if offset is not None else 0.0
        for i in range(len(self.joints) - 1):
            _capsule(
                surface, color,
                self.joints[i] + shift, self.joints[i + 1] + shift,
                self.radii[i] * shrink + grow, self.radii[i + 1] * shrink + grow,
                cap_a=base_cap or i > 0,
            )


def _palm_faces_camera(handedness: str, points: np.ndarray) -> bool:
    v1 = points[5] - points[WRIST]
    v2 = points[17] - points[WRIST]
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    return (cross > 0) == (handedness == "Right")


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t


def _curve(a: np.ndarray, control: np.ndarray, b: np.ndarray, steps: int = 12) -> list[np.ndarray]:
    """Quadratic Bezier from a to b bent toward `control`."""
    return [(1 - t) ** 2 * a + 2 * (1 - t) * t * control + t * t * b for t in np.linspace(0, 1, steps)]


def _mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


class _HandShape:
    """The hand's drawable geometry in layer pixels, shared by the shadow and the hand itself."""

    def __init__(self, points: np.ndarray, scale: float) -> None:
        self.points = points.astype(float)
        self.scale = scale
        self.palm = [self.points[i] for i in PALM]
        self.fingers = {name: _Finger(self.points, idx, radii, scale) for name, (idx, radii) in FINGERS.items()}
        wrist = self.points[WRIST]
        self.wrist = wrist
        self.away = _unit(wrist - self.points[MIDDLE_MCP], (0.0, 1.0))
        self.across = np.array([-self.away[1], self.away[0]])
        self.up = -self.away
        self.arm_start = wrist + self.away * scale * 0.2
        self.arm_end = wrist + self.away * scale * SLEEVE_LENGTH
        self.arm_r = scale * SLEEVE_RADIUS

    def silhouette(self, surface: pygame.Surface, color, ratio: float = 1.0, offset=np.zeros(2)) -> None:
        """Fills the whole hand and sleeve outline, scaled by `ratio` (for the low-res shadow)."""
        def at(p):
            return (p + offset) * ratio
        _capsule(surface, color, at(self.arm_start), at(self.arm_end), self.arm_r * ratio, self.arm_r * ratio)
        rounding = self.scale * PALM_ROUNDING * ratio
        _rounded_polygon(surface, color, [at(p) for p in self.palm], rounding)
        for finger in self.fingers.values():
            for i in range(len(finger.joints) - 1):
                _capsule(surface, color, at(finger.joints[i]), at(finger.joints[i + 1]),
                         finger.radii[i] * ratio, finger.radii[i + 1] * ratio)


def _draw_shadow(layer: pygame.Surface, shape: _HandShape) -> None:
    """Flat drop shadow under the hand. Drawn first on the empty layer, so its alpha is kept as is."""
    shape.silhouette(layer, DROP_SHADOW, 1.0, SHADOW_OFFSET * shape.scale)


def _draw_sleeve(surface: pygame.Surface, shape: _HandShape, sleeve: tuple[int, int, int],
                 outline: float, light: np.ndarray) -> None:
    s, a, b, r = shape.scale, shape.arm_start, shape.arm_end, shape.arm_r
    sleeve_dark = _mix(sleeve, (0, 0, 0), 0.22)
    sleeve_light = _mix(sleeve, (255, 255, 255), 0.35)
    _capsule(surface, OUTLINE, a, b, r + outline, r + outline)
    _capsule(surface, sleeve_dark, a, b, r, r)
    _capsule(surface, sleeve, a + light * 2, b + light * 2, r * 0.86, r * 0.86)
    # A lit stripe along the side facing the light gives the sleeve a round, fabric look.
    lit_side = shape.across if float(shape.across @ LIGHT_DIR) > 0 else -shape.across
    stripe = lit_side * r * 0.5
    _capsule(surface, sleeve_light, a + stripe + shape.away * s * 0.25, b + stripe, r * 0.13, r * 0.13)
    for along, side in ((0.75, -0.42), (0.95, 0.38), (1.2, -0.05), (1.45, -0.45), (1.6, 0.4)):
        dot = shape.wrist + shape.away * s * along + shape.across * r * side
        pygame.draw.circle(surface, sleeve_dark, dot + np.array([0.0, s * 0.012]), s * 0.068)
        pygame.draw.circle(surface, DOT, dot, s * 0.062)
    # Soft folds where the sleeve bunches up behind the cuff.
    for along, side, bend in ((0.55, -0.55, 0.06), (0.62, 0.35, -0.05)):
        start = shape.wrist + shape.away * s * along + shape.across * r * side
        end = start + shape.across * r * 0.45 + shape.away * s * 0.05
        control = _lerp(start, end, 0.5) + shape.away * s * bend
        pygame.draw.lines(surface, sleeve_dark, False, _curve(start, control, end), max(1, round(outline * 0.8)))


def _draw_cuff(surface: pygame.Surface, shape: _HandShape, outline: float, light: np.ndarray) -> None:
    s, r = shape.scale, shape.arm_r
    puffs = [shape.wrist + shape.away * s * 0.32 + shape.across * r * t for t in np.linspace(-1.0, 1.0, 5)]
    for puff in puffs:
        pygame.draw.circle(surface, OUTLINE, puff, s * 0.15 + outline)
    for puff in puffs:
        pygame.draw.circle(surface, CUFF_SHADOW, puff, s * 0.15)
    for puff in puffs:
        pygame.draw.circle(surface, CUFF, puff + light * 1.2, s * 0.12)
    for puff in puffs:
        pygame.draw.circle(surface, DOT, puff + light * 2.6, s * 0.035)


def _draw_palm(surface: pygame.Surface, shape: _HandShape, palm_faces: bool, outline: float,
               light: np.ndarray) -> None:
    s, p = shape.scale, shape.points
    rounding = s * PALM_ROUNDING
    _rounded_polygon(surface, OUTLINE, shape.palm, rounding + outline)
    _rounded_polygon(surface, SKIN_SHADOW, shape.palm, rounding)
    centroid = np.mean(shape.palm, axis=0)
    inset = [centroid + (q - centroid) * 0.88 + light * 1.2 for q in shape.palm]
    face = PALM_SKIN if palm_faces else SKIN
    _rounded_polygon(surface, face, inset, rounding * 0.9)
    line = max(1, round(outline * 0.55))

    if palm_faces:
        # Fleshy pads under the fingers and at the base of the thumb, then the three palm lines.
        pygame.draw.polygon(surface, PALM_PAD, _ellipse(centroid + shape.up * s * 0.05, shape.up, s * 0.42, s * 0.5))
        thenar = _lerp(p[1], centroid, 0.45)
        pygame.draw.polygon(surface, PALM_PAD, _ellipse(thenar, _unit(p[2] - p[0]), s * 0.36, s * 0.2))
        heart_start = _lerp(p[17], p[0], 0.2)
        heart_end = _lerp(_lerp(p[5], p[9], 0.5), centroid, 0.3)
        heart = _curve(heart_start, _lerp(p[13], centroid, 0.55), heart_end)
        life_start = _lerp(_lerp(p[5], p[1], 0.45), centroid, 0.15)
        life_end = _lerp(p[0], p[1], 0.45)
        life = _curve(life_start, _lerp(centroid, p[1], 0.15), life_end)
        head = _curve(life_start, centroid, _lerp(p[17], p[0], 0.5))
        for crease in (heart, life, head):
            pygame.draw.lines(surface, PALM_LINE, False, crease, line)
    else:
        # Back of the hand: soft shine on the knuckles and a broad highlight.
        gloss_at = centroid + light * 4 + shape.up * s * 0.08
        pygame.draw.polygon(surface, GLOSS, _ellipse(gloss_at, _unit(shape.across + shape.up * 0.4), s * 0.34, s * 0.13))
        for knuckle in (5, 9, 13, 17):
            spot = _lerp(p[knuckle], centroid, 0.12) + light * 1.5
            pygame.draw.polygon(surface, KNUCKLE, _ellipse(spot, shape.across, s * 0.11, s * 0.06, 12))


def _draw_finger(surface: pygame.Surface, name: str, finger: "_Finger", palm_faces: bool,
                 outline: float, light: np.ndarray) -> None:
    finger.draw(surface, OUTLINE, grow=outline, base_cap=False)
    finger.draw(surface, SKIN_DEEP)
    finger.draw(surface, SKIN_SHADOW, shrink=0.9, offset=light * 0.5)
    finger.draw(surface, SKIN, shrink=0.74, offset=light * 1.1)
    # Lit ridge along the finger, stopping short of the tip.
    ridge = _Finger.__new__(_Finger)
    ridge.joints, ridge.radii = finger.joints[:-1] + [_lerp(finger.joints[-2], finger.joints[-1], 0.6)], finger.radii
    ridge.draw(surface, SKIN_LIGHT, shrink=0.28, offset=light * 2.4)

    # Creases across the bendable joints.
    line = max(1, round(outline * 0.5))
    for j in (1, 2):
        before, here, after = finger.joints[j - 1], finger.joints[j], finger.joints[j + 1]
        along = _unit(after - before)
        across = np.array([-along[1], along[0]])
        half = finger.radii[j] * 0.5
        bulge = along * finger.radii[j] * (0.15 if palm_faces else -0.15)
        pygame.draw.lines(surface, CREASE, False, _curve(here - across * half, here + bulge, here + across * half, 8), line)

    tip, radius = finger.joints[-1], finger.radii[-1]
    if palm_faces:
        pygame.draw.circle(surface, BLUSH, tip + finger.tip_dir * radius * 0.2, radius * 0.55)
        pygame.draw.circle(surface, GLOSS, tip + light * 1.6, radius * 0.22)
        return
    # Back of the hand: a rounded fingernail with a pale moon and a glint. A curled finger shows
    # its knuckle to the camera, not its nail.
    straightness = float(_unit(finger.joints[1] - finger.joints[0]) @ _unit(finger.joints[3] - finger.joints[2]))
    if straightness < NAIL_MIN_STRAIGHTNESS:
        return
    nail_at = tip - finger.tip_dir * radius * 0.05
    length, width = radius * 1.45, radius * 1.2
    pygame.draw.polygon(surface, NAIL_EDGE, _ellipse(nail_at, finger.tip_dir, length + outline * 0.8, width + outline * 0.8))
    pygame.draw.polygon(surface, NAIL, _ellipse(nail_at, finger.tip_dir, length, width))
    pygame.draw.polygon(surface, NAIL_MOON, _ellipse(nail_at - finger.tip_dir * length * 0.28, finger.tip_dir, length * 0.32, width * 0.6))
    pygame.draw.circle(surface, DOT, nail_at + light * 1.4 + finger.tip_dir * length * 0.15, radius * 0.16)


def _draw_charge_star(surface: pygame.Surface, shape: _HandShape, outline: float, now: float) -> None:
    p, s = shape.points, shape.scale
    tips = [p[t] for t in FLICK_FINGERS.values()]
    held = min(tips, key=lambda q: float(np.linalg.norm(q - p[THUMB_TIP])))
    center = (held + p[THUMB_TIP]) / 2 - shape.up * s * 0.22
    pulse = 1 + 0.12 * math.sin(now * 16)
    spin = now * 3
    outer, inner = s * 0.2 * pulse, s * 0.09 * pulse
    pygame.draw.polygon(surface, OUTLINE, _star(center, outer + outline, inner + outline * 0.5, spin))
    pygame.draw.polygon(surface, STAR, _star(center, outer, inner, spin))
    pygame.draw.polygon(surface, GLOSS, _star(center + LIGHT_DIR * outer * 0.12, outer * 0.45, inner * 0.45, spin))
    for i in range(3):
        a = -spin * 1.5 + i * 2 * math.pi / 3
        sparkle = center + np.array([math.cos(a), math.sin(a)]) * s * 0.32
        pygame.draw.circle(surface, OUTLINE, sparkle, s * 0.04 + outline * 0.6)
        pygame.draw.circle(surface, STAR, sparkle, s * 0.04)


def _draw_hand_layer(surface: pygame.Surface, points: np.ndarray, depth: np.ndarray | None,
                     handedness: str, sleeve: tuple[int, int, int], charged: bool, now: float,
                     scale: float) -> None:
    outline = scale * OUTLINE_WIDTH
    light = LIGHT_DIR * scale * 0.035
    shape = _HandShape(points, scale)
    # Paint far fingers first so nearer ones overlap them.
    if depth is not None:
        order = sorted(shape.fingers, key=lambda n: -float(np.mean(depth[list(FINGERS[n][0][1:])])))
    else:
        order = list(shape.fingers)
    palm_faces = _palm_faces_camera(handedness, points)

    _draw_shadow(surface, shape)
    _draw_sleeve(surface, shape, sleeve, outline, light)
    _draw_cuff(surface, shape, outline, light)
    _draw_palm(surface, shape, palm_faces, outline, light)
    for name in order:
        _draw_finger(surface, name, shape.fingers[name], palm_faces, outline, light)
    if charged:
        _draw_charge_star(surface, shape, outline, now)


def render_cartoon_hand(points: np.ndarray, depth: np.ndarray | None, handedness: str,
                        sleeve: tuple[int, int, int], charged: bool, now: float,
                        clip: pygame.Rect, scale: float) -> tuple[pygame.Surface, pygame.Rect] | None:
    """Renders the hand to an image and the screen rect to blit it at.

    `points` are the 21 landmarks in screen pixels, `scale` the hand size (wrist to middle
    knuckle) in pixels; only the part inside `clip` is rendered.
    """
    away = _unit(points[WRIST] - points[MIDDLE_MCP], (0.0, 1.0))
    arm_end = points[WRIST] + away * scale * SLEEVE_LENGTH
    extent = np.vstack([points, arm_end])
    margin = scale * 0.7
    left, top = np.floor(extent.min(axis=0) - margin)
    right, bottom = np.ceil(extent.max(axis=0) + margin)
    area = pygame.Rect(int(left), int(top), int(right - left), int(bottom - top)).clip(clip)
    if area.width <= 0 or area.height <= 0:
        return None

    size = (area.width * SUPERSAMPLE, area.height * SUPERSAMPLE)
    layer = _canvas(size)
    local = (points - area.topleft) * SUPERSAMPLE
    _draw_hand_layer(layer, local, depth, handedness, sleeve, charged, now, scale * SUPERSAMPLE)
    # Downscale with OpenCV straight from the surface memory: much faster than
    # pygame.transform.smoothscale or copying the pixels out with tobytes.
    image = pygame.Surface(area.size, pygame.SRCALPHA)
    small = cv2.resize(_pixels(layer), area.size, interpolation=cv2.INTER_AREA)
    _pixels(image)[...] = small
    return image, area


def _pixels(surface: pygame.Surface) -> np.ndarray:
    """(height, width, 4) uint8 view of a 32-bit surface's memory (channel order as stored)."""
    rows = np.asarray(surface.get_view("2")).T  # (height, width) uint32, rows may be padded
    return rows.view(np.uint8).reshape(surface.get_height(), surface.get_width(), 4)


_canvas_surface: pygame.Surface | None = None


def _canvas(size: tuple[int, int]) -> pygame.Surface:
    """A cleared drawing area of `size`, reusing one large surface instead of allocating per frame."""
    global _canvas_surface
    if _canvas_surface is None or _canvas_surface.get_width() < size[0] or _canvas_surface.get_height() < size[1]:
        current = _canvas_surface.get_size() if _canvas_surface is not None else (0, 0)
        _canvas_surface = pygame.Surface((max(size[0], current[0]), max(size[1], current[1])), pygame.SRCALPHA)
    layer = _canvas_surface.subsurface((0, 0, *size))
    layer.fill((0, 0, 0, 0))
    return layer
