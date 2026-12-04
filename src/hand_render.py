"""Draws a tracked hand as a cute cartoon hand at a fixed on-screen size."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pygame

from hand_tracking import CHARGE_DISTANCE, FLICK_FINGERS, MIDDLE_MCP, THUMB_TIP, WRIST, Hand, palm_center


SUPERSAMPLE = 2  # draw at 2x and scale down for smooth edges

# Classic cartoon glove: white with a thick ink outline and a little cool-gray shading.
OUTLINE = (22, 20, 26)
GLOVE = (255, 255, 255)
GLOVE_SHADE = (222, 225, 234)  # shadow side of fingers, palm and cuff
GLOVE_DEEP = (196, 200, 214)  # stitching on the back and the inside of the cuff rim
GLOSS = (255, 255, 255)
DOT = (255, 255, 255)
STAR = (255, 222, 89)
DROP_SHADOW = (0, 0, 0, 60)

LIGHT_DIR = np.array([-0.6, -0.8])  # light comes from the upper left
OUTLINE_WIDTH = 0.04  # all sizes below are in hand sizes (wrist to middle knuckle)
SHADOW_OFFSET = np.array([0.08, 0.14])

PALM = (0, 1, 5, 9, 13, 17)
PALM_ROUNDING = 0.1
FINGER_LENGTH = 0.9  # a bit shorter than real, but long enough for the glove's sausage fingers to read
CONTACT_RANGE = 0.7  # thumb-fingertip distance (hand sizes) below which the drawn tips are kept together
FOLD_MIN_BEND = 0.3  # radians; a joint bent more than this gets an ink fold line on its inner side
FOLD_FULL_BEND = 1.3  # radians; bend at which the fold line reaches its full length
# Landmark chains (base to tip) and joint radii. Glove fingers are plump and end in a slightly
# swollen, rounded tip.
FINGERS = {
    "thumb": ((1, 2, 3, 4), (0.13, 0.116, 0.108, 0.11)),
    "index": ((5, 6, 7, 8), (0.094, 0.088, 0.086, 0.092)),
    "middle": ((9, 10, 11, 12), (0.096, 0.09, 0.088, 0.094)),
    "ring": ((13, 14, 15, 16), (0.091, 0.085, 0.083, 0.089)),
    "pinky": ((17, 18, 19, 20), (0.08, 0.075, 0.073, 0.078)),
}
CUFF_START = 0.02  # cuff runs from here (hand sizes past the wrist) ...
CUFF_END = 0.3  # ... to its rolled rim, flaring like a bell
CUFF_WIDTH = (0.3, 0.44)  # half width at the wrist and at the rim
CUFF_RIM = 0.06  # thickness of the rolled rim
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
    (the thumb and index finger grow from different bases). Moves the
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
    """Bell-shaped glove cuff flaring from the wrist, ending in a thick rolled rim."""
    s, w, away, across = shape.scale, shape.wrist, shape.away, shape.across
    near, far = w + away * s * CUFF_START, w + away * s * CUFF_END
    near_w, far_w = CUFF_WIDTH[0] * s, CUFF_WIDTH[1] * s
    bell = [near - across * near_w, near + across * near_w, far + across * far_w, far - across * far_w]
    rim_a, rim_b, rim_r = far - across * far_w, far + across * far_w, CUFF_RIM * s

    # The rim goes on top of the bell, so draw the bell first with its own outline.
    _rounded_polygon(surface, OUTLINE, bell, outline)
    pygame.draw.polygon(surface, GLOVE_SHADE, bell)
    centroid = np.mean(bell, axis=0)
    pygame.draw.polygon(surface, GLOVE, [centroid + (q - centroid) * 0.8 + light * 1.4 for q in bell])
    _capsule(surface, OUTLINE, rim_a, rim_b, rim_r + outline, rim_r + outline)
    _capsule(surface, GLOVE_SHADE, rim_a, rim_b, rim_r, rim_r)
    shrink = across * rim_r * 0.25
    _capsule(surface, GLOVE, rim_a + shrink + light * 0.8, rim_b - shrink + light * 0.8, rim_r * 0.62, rim_r * 0.62)


def _draw_palm(surface: pygame.Surface, shape: _HandShape, palm_faces: bool, outline: float,
               light: np.ndarray) -> None:
    s, p = shape.scale, shape.points
    rounding = s * PALM_ROUNDING
    _rounded_polygon(surface, OUTLINE, shape.palm, rounding + outline)
    _rounded_polygon(surface, GLOVE_SHADE, shape.palm, rounding)
    centroid = np.mean(shape.palm, axis=0)
    inset = [centroid + (q - centroid) * 0.86 + light * 1.3 for q in shape.palm]
    _rounded_polygon(surface, GLOVE, inset, rounding * 0.9)

    if palm_faces:
        # A single ink fold where the thumb's mound meets the palm, as on a cartoon glove.
        start = _lerp(_lerp(p[5], p[1], 0.4), centroid, 0.25)
        end = _lerp(p[0], p[1], 0.35)
        fold = _curve(start, _lerp(centroid, p[1], 0.2), end)
        pygame.draw.lines(surface, OUTLINE, False, fold, max(1, round(outline * 0.6)))
        for dot in (fold[0], fold[-1]):
            pygame.draw.circle(surface, OUTLINE, dot, outline * 0.3)
    else:
        # Back of the glove: three stitched seams running from the wrist toward the knuckles.
        heel = _lerp(p[0], centroid, 0.35)
        line = max(1, round(outline * 0.5))
        for a, b in ((5, 9), (9, 13), (13, 17)):
            target = _lerp(p[a], p[b], 0.5)
            seam_start, seam_end = _lerp(heel, target, 0.3), _lerp(heel, target, 0.72)
            pygame.draw.line(surface, GLOVE_DEEP, seam_start, seam_end, line)
            for dot in (seam_start, seam_end):
                pygame.draw.circle(surface, GLOVE_DEEP, dot, line * 0.5)


def _draw_fold(surface: pygame.Surface, finger: "_Finger", j: int, outline: float) -> None:
    """Ink line on the inner side of a bent joint: the glove fabric pinching as the finger bends.

    A straight joint gets only a faint gray crease; the more the joint bends, the deeper the
    fold line reaches into the finger."""
    before, here, after = finger.joints[j - 1], finger.joints[j], finger.joints[j + 1]
    d0, d1 = _unit(here - before), _unit(after - here)
    bend = math.acos(float(np.clip(d0 @ d1, -1.0, 1.0)))
    radius = finger.radii[j]
    if bend < FOLD_MIN_BEND:
        along = _unit(after - before)
        across = np.array([-along[1], along[0]])
        half = radius * 0.4
        pygame.draw.lines(surface, GLOVE_SHADE, False,
                          _curve(here - across * half, here + along * radius * 0.12, here + across * half, 8),
                          max(1, round(outline * 0.45)))
        return
    inner = _unit(d1 - d0)
    depth = 0.35 + 0.5 * min(1.0, (bend - FOLD_MIN_BEND) / (FOLD_FULL_BEND - FOLD_MIN_BEND))
    start = here + inner * (radius + outline * 0.5)
    end = here + inner * radius * (1 - depth)
    width = max(1, round(outline * 0.75))
    pygame.draw.line(surface, OUTLINE, start, end, width)
    pygame.draw.circle(surface, OUTLINE, end, width * 0.5)


def _draw_finger(surface: pygame.Surface, name: str, finger: "_Finger", palm_faces: bool,
                 outline: float, light: np.ndarray) -> None:
    finger.draw(surface, OUTLINE, grow=outline, base_cap=False)
    finger.draw(surface, GLOVE_SHADE)
    finger.draw(surface, GLOVE, shrink=0.8, offset=light * 1.2)
    for j in (1, 2):
        _draw_fold(surface, finger, j, outline)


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
