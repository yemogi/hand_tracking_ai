"""Computer opponent: picks a shot by simulating candidate flicks, then misses a little on purpose.

Each candidate flicks one of its stones straight at an opponent stone with one of a few powers.
The planner runs a fast copy of the stone physics for each candidate and scores the result
(opponent stones knocked off, own stones lost, stones pushed toward the edge). Planning is spread
over several frames so the game keeps drawing while the computer "thinks".

The difficulty (하/중/상) sets how often it skips the best shot for one of the next few, and how far
its aim and power are off, from clumsy to nearly exact.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np

from stones import GRAVITY, SLIDING_FRICTION, STONE_ELASTICITY, STOP_SPEED_M, StoneBoard, Stone, stone_speed_m


CANDIDATE_POWERS = (0.3, 0.5, 0.7, 0.9)
MAX_TARGET_PAIRS = 14  # (own stone, target) pairs simulated, the most promising first
SIM_STEP = 1 / 240  # seconds
SIM_MAX_TIME = 4.0  # seconds

# Scoring.
KNOCKED_OFF = 10.0  # per opponent stone off the board
LOST = 13.0  # per own stone off the board (losing a stone hurts a bit more than taking one)
EDGE_WEIGHT = 0.004  # per pixel: own stones away from the edge, opponent stones near it



@dataclass(frozen=True)
class Difficulty:
    pick_weights: tuple[float, ...]  # chance of taking the best, 2nd, 3rd ... best shot
    pick_window: float  # never take a shot scoring this much worse than the best
    aim_error_deg: float  # standard deviation of the aim
    power_error: float  # standard deviation of the power (0-1 scale)


DIFFICULTIES = {
    "하": Difficulty(pick_weights=(0.3, 0.25, 0.2, 0.15, 0.1), pick_window=12.0, aim_error_deg=12.0, power_error=0.2),
    "중": Difficulty(pick_weights=(0.5, 0.3, 0.2), pick_window=6.0, aim_error_deg=4.5, power_error=0.1),
    "상": Difficulty(pick_weights=(0.9, 0.1), pick_window=3.0, aim_error_deg=1.5, power_error=0.04),
}
DEFAULT_DIFFICULTY = "중"


@dataclass
class Shot:
    stone: Stone
    direction: np.ndarray  # unit vector, board pixels
    power: float  # 0-1


def simulate(
    positions: np.ndarray, velocities: np.ndarray, radius: float, size: tuple[int, int], px_per_m: float
) -> np.ndarray:
    """Runs the stone physics until everything stops; returns final positions with NaN for stones
    that fell off the board. A lighter copy of StoneBoard's simulation (equal masses, no spin)."""
    pos = positions.astype(float).copy()
    vel = velocities.astype(float).copy()
    alive = np.ones(len(pos), dtype=bool)
    deceleration = SLIDING_FRICTION * GRAVITY * px_per_m * SIM_STEP
    stop = max(deceleration, STOP_SPEED_M * px_per_m)
    diameter = 2 * radius
    restitution = STONE_ELASTICITY * STONE_ELASTICITY
    width, height = size

    for _ in range(int(SIM_MAX_TIME / SIM_STEP)):
        speed = np.hypot(vel[:, 0], vel[:, 1])
        moving = alive & (speed > stop)
        if not moving.any():
            break
        scale = np.where(moving, (speed - deceleration) / np.maximum(speed, 1e-9), 0.0)
        vel *= scale[:, None]
        pos[moving] += vel[moving] * SIM_STEP

        # Collisions involving at least one moving stone.
        for i in np.flatnonzero(moving):
            delta = pos - pos[i]
            distance2 = np.einsum("ij,ij->i", delta, delta)
            close = np.flatnonzero(alive & (distance2 < diameter * diameter))
            for j in close:
                if j == i:
                    continue
                distance = math.sqrt(distance2[j])
                normal = delta[j] / distance if distance > 1e-9 else np.array([1.0, 0.0])
                correction = normal * ((diameter - distance) / 2)
                pos[i] -= correction
                pos[j] += correction
                approach = float((vel[i] - vel[j]) @ normal)
                if approach > 0:
                    impulse = normal * ((1 + restitution) * approach / 2)
                    vel[i] -= impulse
                    vel[j] += impulse

        out = alive & ((pos[:, 0] < 0) | (pos[:, 0] > width) | (pos[:, 1] < 0) | (pos[:, 1] > height))
        if out.any():
            alive &= ~out
            vel[out] = 0

    pos[~alive] = np.nan
    return pos


def edge_distance(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return np.minimum.reduce([points[:, 0], width - points[:, 0], points[:, 1], height - points[:, 1]])


class CpuPlanner:
    """Plans one computer shot over several frames: call `step()` every frame until it returns a Shot."""

    def __init__(
        self, board: StoneBoard, color: str, opponent: str, difficulty: str = DEFAULT_DIFFICULTY,
        rng: random.Random | None = None,
    ) -> None:
        self.board = board
        self.difficulty = DIFFICULTIES[difficulty]
        self.rng = rng or random.Random()
        self.stones = [s for s in board.stones if s.on_board]
        self.positions = np.array([s.position for s in self.stones], dtype=float)
        self.own = np.array([s.color == color for s in self.stones])
        self.opponent = np.array([s.color == opponent for s in self.stones])
        self.candidates = self._candidates()
        self.results: list[tuple[float, int, np.ndarray, float]] = []  # (score, shooter, direction, power)

    def _candidates(self) -> list[tuple[int, np.ndarray, float]]:
        """(shooter index, unit direction, power), the most promising (own, target) pairs first:
        a short, unobstructed line to a target that sits near the edge it would be pushed over."""
        pairs = []
        size = np.array(self.board.size, dtype=float)
        for i in np.flatnonzero(self.own):
            for j in np.flatnonzero(self.opponent):
                line = self.positions[j] - self.positions[i]
                length = float(np.linalg.norm(line))
                if length < 1e-6:
                    continue
                direction = line / length
                # Distance the target would travel along the line before crossing the board edge.
                with np.errstate(divide="ignore"):
                    exits = np.where(direction > 0, (size - self.positions[j]) / direction,
                                     np.where(direction < 0, -self.positions[j] / direction, np.inf))
                to_edge = float(exits.min())
                blocked = self._blocked(i, j, direction, length)
                pairs.append((length + to_edge + (400 if blocked else 0), i, direction))
        pairs.sort(key=lambda p: p[0])
        return [(i, d, p) for _, i, d in pairs[:MAX_TARGET_PAIRS] for p in CANDIDATE_POWERS]

    def _blocked(self, i: int, j: int, direction: np.ndarray, length: float) -> bool:
        """True when another stone sits in the way of stone i sliding to stone j."""
        rel = self.positions - self.positions[i]
        along = rel @ direction
        beside = np.abs(rel @ np.array([-direction[1], direction[0]]))
        inside = (along > 0) & (along < length) & (beside < 2 * self.board.radius)
        inside[[i, j]] = False
        return bool(inside.any())

    def _score(self, final: np.ndarray) -> float:
        on_board = ~np.isnan(final[:, 0])
        score = KNOCKED_OFF * np.count_nonzero(self.opponent & ~on_board)
        score -= LOST * np.count_nonzero(self.own & ~on_board)
        edges = edge_distance(np.nan_to_num(final), self.board.size)
        score += EDGE_WEIGHT * (edges[self.own & on_board].sum() - edges[self.opponent & on_board].sum())
        return float(score)

    def step(self, budget: float = 0.006) -> Shot | None:
        """Simulates candidates for up to `budget` seconds; returns the chosen shot once all are done."""
        deadline = time.perf_counter() + budget
        while self.candidates and time.perf_counter() < deadline:
            shooter, direction, power = self.candidates.pop()
            velocities = np.zeros_like(self.positions)
            velocities[shooter] = direction * stone_speed_m(power) * self.board.px_per_m
            final = simulate(self.positions, velocities, self.board.radius, self.board.size, self.board.px_per_m)
            self.results.append((self._score(final), shooter, direction, power))
        if self.candidates:
            return None
        return self._choose()

    def _choose(self) -> Shot | None:
        if not self.results:
            return None
        level = self.difficulty
        ranked = sorted(self.results, key=lambda r: r[0], reverse=True)
        best = ranked[0][0]
        options = [r for r in ranked[: len(level.pick_weights)] if r[0] >= best - level.pick_window]
        _, shooter, direction, power = self.rng.choices(options, weights=level.pick_weights[: len(options)])[0]

        # Human-like error in aim and power.
        angle = math.radians(self.rng.gauss(0.0, level.aim_error_deg))
        cos, sin = math.cos(angle), math.sin(angle)
        direction = np.array([direction[0] * cos - direction[1] * sin, direction[0] * sin + direction[1] * cos])
        power = min(max(power + self.rng.gauss(0.0, level.power_error), 0.15), 1.0)
        return Shot(self.stones[shooter], direction, power)
