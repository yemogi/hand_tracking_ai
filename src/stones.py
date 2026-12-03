"""Go stone physics: stones slide on the board, collide with each other, and are flicked by a finger.

The simulation runs in board pixels but every constant is a real-world value, converted with
`px_per_m` (stone diameter in pixels / real stone diameter), so a flick at a given finger speed
moves a stone as far as it would on a real board.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from pygame import Vector2

try:
    import pymunk
except ImportError:
    pymunk = None


STONE_DIAMETER_M = 0.0222  # standard go stone
STONE_MASS_KG = 0.0055  # glass / slate go stones weigh about 5-6 g
GRAVITY = 9.81  # m/s^2
SLIDING_FRICTION = 0.25  # kinetic friction coefficient of a stone sliding on a wooden board
STONE_ELASTICITY = 0.92  # per shape; stone-on-stone restitution is the product (~0.85)
STOP_SPEED_M = 0.005  # m/s; slower stones are stopped

# The flicking finger, modeled as a small mass hitting the stone.
FINGER_MASS_KG = {"index": 0.010, "middle": 0.012, "thumb": 0.016}  # effective mass of the flicking digit
FINGER_ELASTICITY = 0.5  # restitution between a fingertip (soft) and a stone
FINGER_RADIUS_M = 0.008  # fingertip half-width
FINGER_TRAVEL_M = 0.05  # how far the tip travels during a flick; stones further along are missed
MAX_FINGER_SPEED = 5.0  # m/s; caps tracking glitches

SUBSTEP = 1 / 480  # seconds; small enough that fast stones can't pass through each other
FALL_TIME = 0.35  # seconds a stone takes to drop off the board edge


@dataclass
class CircleBody:
    position: Vector2
    velocity: Vector2


@dataclass
class Stone:
    color: str  # "black" or "white"
    body: pymunk.Body | CircleBody
    shape: pymunk.Circle | None = None
    falling: float | None = None  # seconds since it went over the edge

    @property
    def position(self) -> np.ndarray:
        return np.array(self.body.position)

    @property
    def on_board(self) -> bool:
        return self.falling is None


@dataclass
class Hit:
    stone: Stone
    contact: np.ndarray  # where the fingertip met the stone (board pixels)
    velocity: np.ndarray  # stone velocity right after the hit (px/s)


class StoneBoard:
    def __init__(self, size: tuple[int, int], stone_diameter_px: float) -> None:
        self.size = size
        self.px_per_m = stone_diameter_px / STONE_DIAMETER_M
        self.radius = stone_diameter_px / 2
        self.space = pymunk.Space() if pymunk is not None else None
        self.stones: list[Stone] = []
        self._accumulator = 0.0

    def add_stone(self, color: str, position: tuple[float, float]) -> Stone:
        if self.space is None:
            stone = Stone(color, CircleBody(Vector2(position), Vector2()))
        else:
            body = pymunk.Body(STONE_MASS_KG, pymunk.moment_for_circle(STONE_MASS_KG, 0, self.radius))
            body.position = position
            shape = pymunk.Circle(body, self.radius)
            shape.elasticity = STONE_ELASTICITY
            shape.friction = 0.0  # no spin transfer between stones
            self.space.add(body, shape)
            stone = Stone(color, body, shape)
        self.stones.append(stone)
        return stone

    def clear(self) -> None:
        if self.space is not None:
            for stone in self.stones:
                if stone.on_board:
                    self.space.remove(stone.body, stone.shape)
        self.stones = []

    @property
    def moving(self) -> bool:
        return any(s.on_board and any(s.body.velocity) for s in self.stones)

    # --- flicking -------------------------------------------------------------------------------

    def find_hit(self, origin: np.ndarray, direction: np.ndarray) -> tuple[Stone, np.ndarray] | None:
        """The first stone the fingertip runs into when it moves from `origin` along `direction`,
        with the fingertip position at contact. Both in board pixels."""
        d = direction / max(float(np.linalg.norm(direction)), 1e-9)
        reach = self.radius + FINGER_RADIUS_M * self.px_per_m
        travel = FINGER_TRAVEL_M * self.px_per_m
        best: tuple[float, Stone] | None = None
        for stone in self.stones:
            if not stone.on_board:
                continue
            rel = stone.position - origin
            along = float(rel @ d)
            miss2 = float(rel @ rel) - along * along
            if along < 0 and float(rel @ rel) > reach * reach:
                continue  # behind the finger
            if miss2 > reach * reach:
                continue  # passes beside it
            # Path length until the fingertip touches the stone (0 if it already touches it).
            s = max(along - math.sqrt(reach * reach - miss2), 0.0)
            if s <= travel and (best is None or s < best[0]):
                best = (s, stone)
        if best is None:
            return None
        return best[1], origin + d * best[0]

    def flick(self, origin: np.ndarray, direction: np.ndarray, speed_m: float, finger: str) -> Hit | None:
        """Applies a flick: fingertip at `origin` moving along `direction` at `speed_m` (m/s)."""
        found = self.find_hit(origin, direction)
        if found is None:
            return None
        stone, contact = found
        d = direction / max(float(np.linalg.norm(direction)), 1e-9)
        normal = stone.position - contact
        normal /= max(float(np.linalg.norm(normal)), 1e-9)
        # Only the finger's velocity along the contact normal pushes the stone, along that normal:
        # a glancing hit sends the stone off at an angle, and slower.
        approach = min(speed_m, MAX_FINGER_SPEED) * float(d @ normal)
        if approach <= 0:
            return None
        finger_mass = FINGER_MASS_KG.get(finger, FINGER_MASS_KG["index"])
        # 1D collision of the finger (mass m_f) with a resting stone (m_s), restitution e:
        #   v_stone = (1 + e) * m_f / (m_f + m_s) * v_finger
        stone_speed = (1 + FINGER_ELASTICITY) * finger_mass / (finger_mass + STONE_MASS_KG) * approach
        velocity = normal * stone_speed * self.px_per_m
        body_velocity = stone.body.velocity
        stone.body.velocity = body_velocity + type(body_velocity)(*velocity)
        return Hit(stone, contact, velocity)

    def stop_distance_m(self, speed_m: float) -> float:
        """How far a stone sliding at `speed_m` travels before friction stops it."""
        return speed_m * speed_m / (2 * SLIDING_FRICTION * GRAVITY)

    # --- simulation -------------------------------------------------------------------------------

    def update(self, dt: float) -> None:
        self._accumulator += min(dt, 0.1)
        while self._accumulator >= SUBSTEP:
            self._accumulator -= SUBSTEP
            self._step(SUBSTEP)
        for stone in self.stones:
            if stone.falling is not None:  # keeps drifting outward while it drops
                stone.falling += dt
                stone.body.position += stone.body.velocity * min(dt, 0.1)

    def _step(self, dt: float) -> None:
        deceleration = SLIDING_FRICTION * GRAVITY * self.px_per_m * dt  # px/s lost per step
        stop = STOP_SPEED_M * self.px_per_m
        on_board = [stone for stone in self.stones if stone.on_board]
        for stone in on_board:
            velocity = stone.body.velocity
            speed = math.hypot(*velocity)
            if speed <= max(deceleration, stop):
                stone.body.velocity = velocity * 0
            else:
                stone.body.velocity = velocity * ((speed - deceleration) / speed)
            if self.space is not None:
                stone.body.angular_velocity = 0

        if self.space is None:
            self._step_circles(on_board, dt)
        else:
            self.space.step(dt)

        width, height = self.size
        for stone in on_board:
            x, y = stone.body.position
            if not (0 <= x <= width and 0 <= y <= height):
                # The center went past the board edge: the stone tips over and falls off.
                stone.falling = 0.0
                if self.space is not None:
                    self.space.remove(stone.body, stone.shape)
        self.stones = [s for s in self.stones if s.falling is None or s.falling < FALL_TIME]

    def _step_circles(self, stones: list[Stone], dt: float) -> None:
        for stone in stones:
            stone.body.position += stone.body.velocity * dt

        diameter = 2 * self.radius
        for first, second in combinations(stones, 2):
            a, b = first.body, second.body
            delta = b.position - a.position
            distance_squared = delta.length_squared()
            if distance_squared > diameter * diameter:
                continue

            distance = math.sqrt(distance_squared)
            normal = delta / distance if distance else Vector2(1, 0)
            correction = normal * ((diameter - distance) / 2)
            a.position -= correction
            b.position += correction

            # Both stones have equal mass and no spin transfer.
            approach = (a.velocity - b.velocity).dot(normal)
            if approach > 0:
                impulse = normal * ((1 + STONE_ELASTICITY**2) * approach / 2)
                a.velocity -= impulse
                b.velocity += impulse
