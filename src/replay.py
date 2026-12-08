"""Slow-motion replay of a shot that knocked several stones off the board.

From the moment a stone is struck until every stone has stopped, each frame's stone positions are
recorded. If REPLAY_MIN_FALLEN or more stones fell off in that time, the recording is played back
at REPLAY_SPEED (unless they were all the shooter's own stones), with a blinking "Replay" label in the upper left of the screen. The game waits for
the replay to end before the next turn starts.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import pygame

from stones import Stone


REPLAY_MIN_FALLEN = 2  # stones a single shot must knock off for a replay
REPLAY_SPEED = 0.2  # playback speed (1 = real time)
REPLAY_LEAD = 0.6  # seconds the first frame is held before playback starts
REPLAY_HOLD = 0.3  # seconds the last frame is held before the game goes on
REPLAY_TURN_PAUSE = 0.2  # seconds after the replay before the next turn starts
REPLAY_BLINK = 0.5  # seconds the label stays on, then off
REPLAY_LABEL_POS = (40, 28)  # top-left corner of the label on screen
REPLAY_LABEL_COLOR = (255, 255, 255)
REPLAY_LABEL_SHADOW = (0, 0, 0, 140)  # keeps the white text readable on the light wood
REPLAY_LABEL_SIZE = 72


@dataclass
class StoneSnapshot:
    """A stone as it was in one recorded frame; drawn like a live Stone."""
    number: int
    color: str
    position: np.ndarray  # board pixels
    falling: float | None  # seconds since it went over the edge, None while on the board

    @property
    def on_board(self) -> bool:
        return self.falling is None


Frame = dict[int, StoneSnapshot]  # stone number -> snapshot


class ShotRecording:
    """Stone positions frame by frame, from the strike until the stones settle."""

    def __init__(self, now: float, stones: list[Stone], shooter: str) -> None:
        self.start = now
        self.shooter = shooter  # color of the stone that was struck
        self.times: list[float] = []  # seconds since the recording started
        self.frames: list[Frame] = []
        self.capture(now, stones)

    def capture(self, now: float, stones: list[Stone]) -> None:
        frame = {
            stone.number: StoneSnapshot(stone.number, stone.color, stone.position, stone.falling)
            for stone in stones
        }
        self.times.append(now - self.start)
        self.frames.append(frame)

    def fallen(self, color: str | None = None) -> int:
        """How many stones (of `color`, or of any color) went off the board between the first
        and the last frame."""
        def on_board(frame: Frame) -> int:
            return sum(
                1 for snapshot in frame.values()
                if snapshot.on_board and (color is None or snapshot.color == color)
            )
        return on_board(self.frames[0]) - on_board(self.frames[-1])

    @property
    def worth_replaying(self) -> bool:
        """REPLAY_MIN_FALLEN or more stones fell off, and not only the shooter's own: at least
        one opponent stone went with them."""
        fallen = self.fallen()
        return fallen >= REPLAY_MIN_FALLEN and fallen > self.fallen(self.shooter)


class Replay:
    """Plays a ShotRecording back in slow motion."""

    def __init__(self, recording: ShotRecording, started_at: float, font: pygame.font.Font) -> None:
        self.recording = recording
        self.started_at = started_at
        self.length = recording.times[-1]  # recorded seconds
        self.duration = REPLAY_LEAD + self.length / REPLAY_SPEED + REPLAY_HOLD
        self.label = self._render_label(font)

    @staticmethod
    def _render_label(font: pygame.font.Font) -> pygame.Surface:
        text = font.render("Replay", True, REPLAY_LABEL_COLOR)
        shadow = font.render("Replay", True, REPLAY_LABEL_SHADOW[:3])
        shadow.set_alpha(REPLAY_LABEL_SHADOW[3])
        label = pygame.Surface((text.get_width() + 3, text.get_height() + 3), pygame.SRCALPHA)
        label.blit(shadow, (3, 3))
        label.blit(text, (0, 0))
        return label

    def finished(self, now: float) -> bool:
        return now - self.started_at >= self.duration

    def stones_at(self, now: float) -> list[StoneSnapshot]:
        """The stones as they were at this point of the slowed-down shot, interpolated between
        the two recorded frames around it so the slow motion stays smooth."""
        t = min(max((now - self.started_at - REPLAY_LEAD) * REPLAY_SPEED, 0.0), self.length)
        times, frames = self.recording.times, self.recording.frames
        i = max(bisect_right(times, t) - 1, 0)
        if i + 1 >= len(frames):
            return list(frames[-1].values())
        span = times[i + 1] - times[i]
        a = (t - times[i]) / span if span > 0 else 0.0
        before, after = frames[i], frames[i + 1]
        stones = []
        for number, first in before.items():
            second = after.get(number)
            if second is None:  # it finished falling off: keep its last recorded state
                stones.append(first)
                continue
            falling = first.falling
            if second.falling is not None:
                falling = (first.falling or 0.0) + a * (second.falling - (first.falling or 0.0))
                if first.falling is None and a < 0.5:
                    falling = None  # still on the board in the nearer frame
            position = first.position + a * (second.position - first.position)
            stones.append(StoneSnapshot(number, first.color, position, falling))
        return stones

    def draw_label(self, screen: pygame.Surface, now: float) -> None:
        """The blinking "Replay" label in the upper left of the screen."""
        if int((now - self.started_at) / REPLAY_BLINK) % 2 == 0:
            screen.blit(self.label, REPLAY_LABEL_POS)
