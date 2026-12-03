"""Draws a tracked hand as a cute cartoon hand at a fixed on-screen size."""

import math

import cv2
import numpy as np
import pygame

from hand_tracking import FLICK_FINGERS, MIDDLE_MCP, THUMB_TIP, WRIST, Hand, palm_center


SUPERSAMPLE = 2  # draw at 2x and scale down for smooth edges

OUTLINE = (92, 52, 52)
SKIN = (255, 206, 165)
SKIN_SHADOW = (236, 170, 132)
PALM_SKIN = (255, 218, 186)
PALM_PAD = (255, 196, 182)
BLUSH = (255, 170, 160)
GLOSS = (255, 243, 230)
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
    return shape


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


def _ellipse(center: np.ndarray, axis: np.ndarray, length: float, width: float, steps: int = 20):
    normal = np.array([-axis[1], axis[0]])
    return [
        center + axis * math.cos(t) * length / 2 + normal * math.sin(t) * width / 2
        for t in np.linspace(0, 2 * math.pi, steps, endpoint=False)
    ]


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


def _draw_hand_layer(surface: pygame.Surface, points: np.ndarray, depth: np.ndarray | None,
                     handedness: str, sleeve: tuple[int, int, int], charged: bool, now: float,
                     scale: float) -> None:
    outline = scale * OUTLINE_WIDTH
    light = LIGHT_DIR * scale * 0.035
    palm = [points[i].astype(float) for i in PALM]
    fingers = {name: _Finger(points, idx, radii, scale) for name, (idx, radii) in FINGERS.items()}
    # Paint far fingers first so nearer ones overlap them.
    if depth is not None:
        order = sorted(fingers, key=lambda n: -float(np.mean(depth[list(FINGERS[n][0][1:])])))
    else:
        order = list(fingers)

    wrist = points[WRIST].astype(float)
    away = _unit(wrist - points[MIDDLE_MCP], (0.0, 1.0))
    across = np.array([-away[1], away[0]])
    arm_start = wrist + away * scale * 0.2
    arm_end = wrist + away * scale * SLEEVE_LENGTH
    arm_r = scale * SLEEVE_RADIUS
    sleeve_dark = tuple(int(c * 0.78) for c in sleeve)

    # 1. Soft drop shadow on the board.
    shadow = SHADOW_OFFSET * scale
    _capsule(surface, DROP_SHADOW, arm_start + shadow, arm_end + shadow, arm_r, arm_r)
    _rounded_polygon(surface, DROP_SHADOW, [p + shadow for p in palm], scale * PALM_ROUNDING)
    for finger in fingers.values():
        finger.draw(surface, DROP_SHADOW, offset=shadow)

    # 2. Polka-dot sleeve.
    _capsule(surface, OUTLINE, arm_start, arm_end, arm_r + outline, arm_r + outline)
    _capsule(surface, sleeve_dark, arm_start, arm_end, arm_r, arm_r)
    _capsule(surface, sleeve, arm_start + light * 2, arm_end + light * 2, arm_r * 0.86, arm_r * 0.86)
    for along, side in ((0.75, -0.42), (0.95, 0.38), (1.2, -0.05), (1.45, -0.45), (1.6, 0.4)):
        dot = wrist + away * scale * along + across * arm_r * side
        pygame.draw.circle(surface, DOT, dot, scale * 0.065)

    # 3. Fluffy cuff: a row of overlapping puffs across the wrist.
    puffs = [wrist + away * scale * 0.32 + across * arm_r * t for t in np.linspace(-1.0, 1.0, 5)]
    for puff in puffs:
        pygame.draw.circle(surface, OUTLINE, puff, scale * 0.15 + outline)
    for puff in puffs:
        pygame.draw.circle(surface, CUFF_SHADOW, puff, scale * 0.15)
    for puff in puffs:
        pygame.draw.circle(surface, CUFF, puff + light * 1.2, scale * 0.12)

    # 4. Round palm with a glossy highlight (or a pink pad when the palm faces the camera).
    palm_faces = _palm_faces_camera(handedness, points)
    centroid = np.mean(palm, axis=0)
    _rounded_polygon(surface, OUTLINE, palm, scale * PALM_ROUNDING + outline)
    _rounded_polygon(surface, SKIN_SHADOW, palm, scale * PALM_ROUNDING)
    inset = [centroid + (p - centroid) * 0.88 + light * 1.2 for p in palm]
    _rounded_polygon(surface, PALM_SKIN if palm_faces else SKIN, inset, scale * PALM_ROUNDING * 0.9)
    up = _unit(points[MIDDLE_MCP] - wrist)
    if palm_faces:
        pygame.draw.polygon(surface, PALM_PAD, _ellipse(centroid + up * scale * 0.05, up, scale * 0.42, scale * 0.5))
    else:
        gloss_at = centroid + light * 4 + up * scale * 0.08
        pygame.draw.polygon(surface, GLOSS, _ellipse(gloss_at, _unit(across + up * 0.4), scale * 0.34, scale * 0.13))

    # 5. Fingers back to front, each with rosy tips and a shine dot.
    for name in order:
        finger = fingers[name]
        finger.draw(surface, OUTLINE, grow=outline, base_cap=False)
        finger.draw(surface, SKIN_SHADOW)
        finger.draw(surface, SKIN, shrink=0.78, offset=light * 1.0)
        tip, radius = finger.joints[-1], finger.radii[-1]
        pygame.draw.circle(surface, BLUSH, tip + finger.tip_dir * radius * 0.2, radius * 0.55)
        pygame.draw.circle(surface, GLOSS, tip + light * 1.6, radius * 0.22)

    # 6. A spinning star while a finger is loaded against the thumb.
    if charged:
        tips = [points[t] for t in FLICK_FINGERS.values()]
        held = min(tips, key=lambda p: float(np.linalg.norm(p - points[THUMB_TIP])))
        center = (held + points[THUMB_TIP]) / 2 - up * scale * 0.22
        pulse = 1 + 0.12 * math.sin(now * 16)
        spin = now * 3
        outer, inner = scale * 0.2 * pulse, scale * 0.09 * pulse
        pygame.draw.polygon(surface, OUTLINE, _star(center, outer + outline, inner + outline * 0.5, spin))
        pygame.draw.polygon(surface, STAR, _star(center, outer, inner, spin))
        for i in range(3):
            a = -spin * 1.5 + i * 2 * math.pi / 3
            sparkle = center + np.array([math.cos(a), math.sin(a)]) * scale * 0.32
            pygame.draw.circle(surface, OUTLINE, sparkle, scale * 0.04 + outline * 0.6)
            pygame.draw.circle(surface, STAR, sparkle, scale * 0.04)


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
