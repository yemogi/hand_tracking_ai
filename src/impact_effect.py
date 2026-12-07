"""Comic-style collision burst shown where a strong flick landed.

A yellow starburst pops at the contact point with a white flash, white speed lines trail behind
it opposite the flick direction, and yellow rays and broken ring arcs fly outward. Everything has
a dark outline so it stays readable on the wooden board. Drawn at 2x and scaled down for smooth edges.
"""
import math
import random

import numpy as np
import pygame

DURATION = 1.0  # seconds
FADE_START = 0.6  # fully opaque until here, then fades out by DURATION
BURST_RADIUS = 60  # screen px
STREAK_LENGTH = 170  # screen px
OUTLINE_PX = 3
EXTENT = 220  # half-width of the drawing canvas in screen px
SUPERSAMPLE = 2

OUTLINE = (45, 24, 10)
ORANGE = (255, 145, 20)
YELLOW = (255, 225, 40)
WHITE = (255, 255, 245)


def _phase(t: float, start: float, end: float) -> float:
    return min(max((t - start) / (end - start), 0.0), 1.0)


def _ease_out(x: float) -> float:
    return 1 - (1 - x) ** 3


def _ribbon(points: list[tuple[float, float]], width: float, pad: float) -> list[tuple[float, float]]:
    """Outline of a polyline that swells from a point at each end to `width` in the middle."""
    left, right = [], []
    last = len(points) - 1
    for i, (x, y) in enumerate(points):
        ax, ay = points[max(i - 1, 0)]
        bx, by = points[min(i + 1, last)]
        length = math.hypot(bx - ax, by - ay) or 1.0
        nx, ny = (ay - by) / length, (bx - ax) / length
        half = width / 2 * math.sin(math.pi * i / last) ** 0.7 + pad
        left.append((x + nx * half, y + ny * half))
        right.append((x - nx * half, y - ny * half))
    return left + right[::-1]


def _stroke(surface: pygame.Surface, points: list[tuple[float, float]], width: float, color, outline: float) -> None:
    if len(points) < 2 or width <= 0:
        return
    pygame.draw.polygon(surface, OUTLINE, _ribbon(points, width, outline))
    pygame.draw.polygon(surface, color, _ribbon(points, width, 0))


def _line(start, end, count: int = 8) -> list[tuple[float, float]]:
    return [
        (start[0] + (end[0] - start[0]) * k / (count - 1), start[1] + (end[1] - start[1]) * k / (count - 1))
        for k in range(count)
    ]


def _arc(center, radius: float, start: float, end: float, count: int = 16) -> list[tuple[float, float]]:
    return [
        (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
        for a in (start + (end - start) * k / (count - 1) for k in range(count))
    ]


class PowerImpact:
    def __init__(self, start: float, center, direction, seed: int | None = None):
        rng = random.Random(seed)
        self.start = start
        self.center = (float(center[0]), float(center[1]))
        if float(np.hypot(direction[0], direction[1])) > 1e-6:
            self.angle = math.atan2(float(direction[1]), float(direction[0]))
        else:
            self.angle = rng.uniform(0, 2 * math.pi)
        # Starburst corners: alternating spikes and valleys, a little irregular like a hand-drawn bang.
        corners = 20
        self.burst = [
            (2 * math.pi * (i + rng.uniform(-0.25, 0.25)) / corners,
             rng.uniform(0.75, 1.2) if i % 2 == 0 else rng.uniform(0.38, 0.5))
            for i in range(corners)
        ]
        self.spin = rng.uniform(0, 2 * math.pi)
        self.rays = [  # (angle, length factor, start delay)
            (2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / 12, rng.uniform(0.6, 1.1), rng.uniform(0.0, 0.08))
            for i in range(12)
        ]
        self.arcs = [  # (start angle, span, radius factor)
            (2 * math.pi * i / 4 + rng.uniform(-0.4, 0.4), rng.uniform(0.6, 1.1), rng.uniform(0.9, 1.1))
            for i in range(4)
        ]
        self.streaks = [  # (sideways offset, length factor, width)
            (offset, rng.uniform(0.55, 1.0), rng.uniform(5, 10))
            for offset in sorted(rng.uniform(-0.65, 0.65) for _ in range(5))
        ]
        self.bend = rng.choice((-1, 1)) * 35

    def finished(self, now: float) -> bool:
        return now - self.start >= DURATION

    def draw(self, screen: pygame.Surface, now: float) -> None:
        t = now - self.start
        if t < 0 or t >= DURATION:
            return
        s = SUPERSAMPLE
        size = EXTENT * 2 * s
        canvas = pygame.Surface((size, size), pygame.SRCALPHA)
        cx = cy = size / 2
        radius = BURST_RADIUS * s
        outline = OUTLINE_PX * s
        fx, fy = math.cos(self.angle), math.sin(self.angle)  # flick direction
        px, py = -fy, fx

        # White speed lines trailing behind the hit: shoot out, then pull in from the tail.
        grow = _ease_out(_phase(t, 0.0, 0.12))
        reach = grow * (1 - _ease_out(_phase(t, 0.2, 0.7)))
        if reach > 0.02:
            for offset, length, width in self.streaks:
                full = STREAK_LENGTH * length * s
                points = []
                for k in range(10):
                    v = reach * k / 9
                    back = radius * 0.4 + full * v
                    side = offset * radius * 0.9 + self.bend * s * v * v
                    points.append((cx - fx * back + px * side, cy - fy * back + py * side))
                _stroke(canvas, points, width * s * (0.4 + 0.6 * reach), WHITE, outline)

        # Yellow rays flying outward and thinning.
        for angle, length, delay in self.rays:
            p = _ease_out(_phase(t, 0.04 + delay, 0.75))
            if p <= 0:
                continue
            inner = radius * (0.9 + 1.1 * p)
            outer = inner + radius * 1.5 * length * (1 - 0.6 * p)
            dx, dy = math.cos(angle), math.sin(angle)
            _stroke(canvas, _line((cx + dx * inner, cy + dy * inner), (cx + dx * outer, cy + dy * outer)),
                    7 * s * (1 - 0.5 * p), YELLOW, outline)

        # Broken ring arcs expanding around the hit.
        p = _ease_out(_phase(t, 0.08, 0.8))
        if p > 0:
            for start, span, factor in self.arcs:
                arc_radius = radius * factor * (0.95 + 0.75 * p)
                _stroke(canvas, _arc((cx, cy), arc_radius, start, start + span), 8 * s * (1 - 0.5 * p), YELLOW, outline)

        # White swoosh curving around the front of the hit.
        sweep = _ease_out(_phase(t, 0.02, 0.14))
        retract = _ease_out(_phase(t, 0.18, 0.55))
        if sweep > retract:
            first = self.angle - 1.4
            _stroke(canvas, _arc((cx, cy), radius * 1.05, first + 2.4 * retract, first + 2.4 * sweep),
                    14 * s, WHITE, outline)

        # The starburst: pops past full size, settles, then collapses while the rays fly on.
        if t < 0.07:
            scale = 1.25 * t / 0.07
        elif t < 0.16:
            scale = 1.25 - 0.25 * _phase(t, 0.07, 0.16)
        else:
            scale = 1.0 - 0.65 * _phase(t, 0.45, DURATION)
        if scale > 0.02:
            spin = self.spin + 0.6 * t

            def star(size: float, pad: float = 0.0, twist: float = 0.0):
                return [
                    (cx + (size * f + pad) * math.cos(a + spin + twist), cy + (size * f + pad) * math.sin(a + spin + twist))
                    for a, f in self.burst
                ]

            body = radius * scale
            pygame.draw.polygon(canvas, OUTLINE, star(body, outline))
            pygame.draw.polygon(canvas, ORANGE, star(body))
            pygame.draw.polygon(canvas, YELLOW, star(body * 0.66, twist=0.15))
            flash = 0.5 - 0.3 * _phase(t, 0.0, 0.3)
            pygame.draw.polygon(canvas, WHITE, star(body * flash, twist=0.3))

        image = pygame.transform.smoothscale(canvas, (EXTENT * 2, EXTENT * 2))
        opacity = (1 - _phase(t, FADE_START, DURATION)) ** 1.3
        image.set_alpha(round(255 * opacity))
        screen.blit(image, image.get_rect(center=(round(self.center[0]), round(self.center[1]))))
