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
FINGER_MASS_KG = {"index": 0.010, "thumb": 0.016}  # effective mass of the flicking digit
FINGER_ELASTICITY = 0.5  # restitution between a fingertip (soft) and a stone
FOLLOW_THROUGH_M = 0.03  # the fingertip keeps going this far past its last tracked position
# Fingertip speed at impact, from the flick's power (0-1). A real flick hits at a few m/s, which the
# camera can't measure directly (see hand_tracking.FULL_POWER_SPEED).
STRIKE_SPEED_MIN = 0.4  # m/s at the weakest flick: the stone slides a few cm
STRIKE_SPEED_MAX = 2.4  # m/s at full power: the stone crosses the whole board
# Hit range: the drawn fingertip, widened by this margin, sweeps its path; MediaPipe places the
# fingertip only to within several millimetres, and the stone is also hit by the finger pad, not a point.
HIT_MARGIN_M = 0.006
OFF_CENTER_EFFECT = 0.35  # how much an off-center hit turns the stone sideways (0: never, 1: rigid physics)

SUBSTEP = 1 / 480  # seconds; small enough that fast stones can't pass through each other
FALL_TIME = 0.35  # seconds a stone takes to drop off the board edge


def stone_speed_m(power: float, finger: str = "index", impact: float = 1.0) -> float:
    """Speed (m/s) a resting stone gets from a flick of `power` (0-1); `impact` < 1 for glancing hits."""
    strike_speed = STRIKE_SPEED_MIN + (STRIKE_SPEED_MAX - STRIKE_SPEED_MIN) * min(max(power, 0.0), 1.0)
    finger_mass = FINGER_MASS_KG.get(finger, FINGER_MASS_KG["index"])
    # 1D collision of the finger (mass m_f) with a resting stone (m_s), restitution e:
    #   v_stone = (1 + e) * m_f / (m_f + m_s) * v_finger
    return (1 + FINGER_ELASTICITY) * finger_mass / (finger_mass + STONE_MASS_KG) * strike_speed * impact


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
    number: int = 0  # never changes, so two players' boards can name the same stone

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


@dataclass
class Collision:
    point: np.ndarray  # where two stones met (board pixels)
    direction: np.ndarray  # velocity of the faster of the two going in (px/s)
    speed_m: float  # relative approach speed along the contact normal (m/s)
    from_power_shot: bool
    body_ids: tuple[int, int]


class StoneBoard:
    def __init__(self, size: tuple[int, int], stone_diameter_px: float) -> None:
        self.size = size
        self.px_per_m = stone_diameter_px / STONE_DIAMETER_M
        self.radius = stone_diameter_px / 2
        self.space = pymunk.Space() if pymunk is not None else None
        if self.space is not None:
            self.space.on_collision(begin=self._on_collision_begin)
        self.stones: list[Stone] = []
        self.collisions: list[Collision] = []  # stone-on-stone hits since the last pop_collisions()
        self.fall_speeds: list[float] = []
        self._power_bodies: set[int] = set()
        self._accumulator = 0.0
        self._next_number = 0

    def add_stone(self, color: str, position: tuple[float, float], number: int | None = None) -> Stone:
        """Adds a resting stone; it is numbered in order unless `number` is given."""
        if number is None:
            number = self._next_number
        self._next_number = max(self._next_number, number + 1)
        if self.space is None:
            stone = Stone(color, CircleBody(Vector2(position), Vector2()), number=number)
        else:
            body = pymunk.Body(STONE_MASS_KG, pymunk.moment_for_circle(STONE_MASS_KG, 0, self.radius))
            body.position = position
            shape = pymunk.Circle(body, self.radius)
            shape.elasticity = STONE_ELASTICITY
            shape.friction = 0.0  # no spin transfer between stones
            self.space.add(body, shape)
            stone = Stone(color, body, shape, number=number)
        self.stones.append(stone)
        return stone

    def clear(self) -> None:
        if self.space is not None:
            for stone in self.stones:
                if stone.on_board:
                    self.space.remove(stone.body, stone.shape)
        self.stones = []
        self.collisions = []
        self.fall_speeds = []
        self._power_bodies.clear()
        self._next_number = 0

    def pop_collisions(self) -> list[Collision]:
        collisions, self.collisions = self.collisions, []
        return collisions

    def mark_shot(self, stone: Stone, powered: bool) -> None:
        body_id = id(stone.body)
        if powered:
            self._power_bodies.add(body_id)
        else:
            self._power_bodies.discard(body_id)

    def _record_collision(self, a, b, normal) -> None:
        """Notes a hit between bodies `a` and `b` (`normal` points from a to b) if they close in."""
        va, vb = np.array(a.velocity, dtype=float), np.array(b.velocity, dtype=float)
        normal = np.array(normal, dtype=float)
        speed_m = float((va - vb) @ normal) / self.px_per_m
        if speed_m <= STOP_SPEED_M:
            return  # resting contact, not a hit
        point = (np.array(a.position, dtype=float) + np.array(b.position, dtype=float)) / 2
        faster = va if va @ va >= vb @ vb else vb
        from_power_shot = (id(a) in self._power_bodies and va @ normal > 0
                           or id(b) in self._power_bodies and vb @ normal < 0)
        if from_power_shot:
            self._power_bodies.update((id(a), id(b)))
        self.collisions.append(Collision(point, faster, speed_m, bool(from_power_shot), (id(a), id(b))))

    def pop_fall_speeds(self) -> list[float]:
        speeds, self.fall_speeds = self.fall_speeds, []
        return speeds

    def _on_collision_begin(self, arbiter, _space, _data) -> None:
        first, second = arbiter.shapes
        self._record_collision(first.body, second.body, arbiter.normal)

    def rotate_left(self) -> None:
        """Turns the board a quarter turn counterclockwise (as seen on screen), stones and all."""
        width, height = self.size
        for stone in self.stones:
            x, y = stone.body.position
            vx, vy = stone.body.velocity
            stone.body.position = type(stone.body.position)(y, width - x)
            stone.body.velocity = type(stone.body.velocity)(vy, -vx)
            if self.space is not None and stone.on_board:
                self.space.reindex_shapes_for_body(stone.body)
        self.size = (height, width)

    @property
    def moving(self) -> bool:
        return any(s.on_board and any(s.body.velocity) for s in self.stones)

    @property
    def settled(self) -> bool:
        """True when every stone has stopped and none is still dropping off the edge."""
        return not self.moving and all(s.on_board for s in self.stones)

    def count(self, color: str) -> int:
        return sum(1 for s in self.stones if s.color == color and s.on_board)

    # --- flicking -------------------------------------------------------------------------------

    def flick(
        self, path: list[np.ndarray], tip_radius: float, power: float, finger: str,
        colors: tuple[str, ...] | None = None,
    ) -> Hit | None:
        """Sweeps the drawn fingertip (a circle of `tip_radius` px plus HIT_MARGIN_M) along `path`
        (board pixels, as drawn frame by frame during the flick) and strikes the first stone it
        touches with a fingertip speed set by `power` (0-1). With `colors`, only stones of those
        colors can be hit; the fingertip passes over the others.

        The stone is pushed mostly along the fingertip's movement at that moment, turned toward the
        contact normal by OFF_CENTER_EFFECT, and hit softer the more glancing the contact is."""
        aim = self.aim(path, tip_radius, colors)
        if aim is None:
            return None
        stone, contact, push, impact = aim
        velocity = push * stone_speed_m(power, finger, impact) * self.px_per_m
        body_velocity = stone.body.velocity
        stone.body.velocity = body_velocity + type(body_velocity)(*velocity)
        return Hit(stone, contact, velocity)

    def aim(
        self, path: list[np.ndarray], tip_radius: float, colors: tuple[str, ...] | None = None,
    ) -> tuple[Stone, np.ndarray, np.ndarray, float] | None:
        """What a fingertip sweeping `path` would hit, without hitting it: (stone, fingertip center
        at contact, unit direction the stone would be sent, impact factor), or None for a miss."""
        found = self._first_contact(path, tip_radius + HIT_MARGIN_M * self.px_per_m, colors)
        if found is None:
            return None
        stone, contact, moving = found
        normal = stone.position - contact
        normal /= max(float(np.linalg.norm(normal)), 1e-9)
        facing = max(float(moving @ normal), 0.0)
        push = moving + (normal - moving) * OFF_CENTER_EFFECT
        push /= max(float(np.linalg.norm(push)), 1e-9)
        return stone, contact, push, 1 - OFF_CENTER_EFFECT * (1 - facing)

    def strike(self, stone: Stone, direction: np.ndarray, power: float, finger: str = "index") -> Hit:
        """A clean, head-on flick of `stone` along `direction` at `power` (0-1), as the computer
        player plays it."""
        direction = np.asarray(direction, dtype=float)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
        velocity = direction * stone_speed_m(power, finger) * self.px_per_m
        stone.body.velocity = type(stone.body.velocity)(*velocity)
        return Hit(stone, stone.position - direction * self.radius, velocity)

    def _first_contact(self, path: list[np.ndarray], tip_radius: float, colors: tuple[str, ...] | None = None):
        """(stone, fingertip center at contact, unit movement direction) for the first stone the
        swept fingertip touches, or None."""
        reach = self.radius + tip_radius
        for p0, p1 in zip(path, path[1:]):
            step = p1 - p0
            length = float(np.linalg.norm(step))
            if length < 1e-6:
                continue
            d = step / length
            best: tuple[float, Stone] | None = None
            for stone in self.stones:
                if not stone.on_board or (colors is not None and stone.color not in colors):
                    continue
                rel = stone.position - p0
                along = float(rel @ d)
                miss2 = float(rel @ rel) - along * along
                if miss2 > reach * reach:
                    continue  # passes beside it
                s = along - math.sqrt(reach * reach - miss2)  # path length until the circles touch
                if s < 0:
                    # Already touching at the start of the step: counts if moving into the stone.
                    if along <= 0 or float(rel @ rel) > reach * reach:
                        continue
                    s = 0.0
                if s <= length and (best is None or s < best[0]):
                    best = (s, stone)
            if best is not None:
                return best[1], p0 + d * best[0], d
        return None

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
                self._power_bodies.discard(id(stone.body))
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
                self._power_bodies.discard(id(stone.body))
                self.fall_speeds.append(math.hypot(*stone.body.velocity) / self.px_per_m)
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
                self._record_collision(a, b, normal)
                impulse = normal * ((1 + STONE_ELASTICITY**2) * approach / 2)
                a.velocity -= impulse
                b.velocity += impulse
