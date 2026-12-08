"""A quiet, looping plucked-string theme for the board."""

import numpy as np
import pygame


BEAT_SECONDS = 60 / 110
MELODY = (
    ((0, 74), (1, 76), (2, 78), (3.5, 81)),
    ((0, 78), (1.5, 76), (2.5, 74)),
    ((0, 71), (1, 74), (2.5, 76)),
    ((0, 78), (1.5, 76), (2.5, 69)),
    ((0, 74), (1, 78), (2, 81), (3.5, 83)),
    ((0, 81), (1.5, 78), (2.5, 76)),
    ((0, 71), (1, 74), (2.5, 76), (3.5, 78)),
    ((0, 76), (1.5, 69), (3, 74)),
)
BASS = ((50, 57), (50, 57), (47, 54), (45, 52), (50, 57), (54, 57), (47, 54), (50, 57))


def compose_loop(rate: int) -> np.ndarray:
    """Wraps ringing notes into the next pass so the loop keeps its natural decay."""
    wave = np.zeros(round(len(MELODY) * 4 * BEAT_SECONDS * rate))

    def pluck(beat: float, note: int, gain: float, decay: float) -> None:
        t = np.arange(round(2.2 * rate)) / rate
        phase = 2 * np.pi * (440 * 2 ** ((note - 69) / 12)) * t
        tone = np.sin(phase) + 0.32 * np.sin(2 * phase) * np.exp(-7 * t)
        tone += 0.16 * np.sin(3 * phase) * np.exp(-14 * t)
        envelope = np.minimum(t / 0.012, 1) * np.exp(-decay * t) * np.clip((2.2 - t) / 0.22, 0, 1)
        start = round(beat * BEAT_SECONDS * rate)
        wave[(start + np.arange(t.size)) % wave.size] += gain * tone * envelope

    for bar, (phrase, (root, fifth)) in enumerate(zip(MELODY, BASS)):
        start = 4 * bar
        pluck(start, root, 0.38, 3.6)
        pluck(start + 2, fifth, 0.22, 4.4)
        for beat, note in phrase:
            pluck(start + beat, note, 0.57 if beat == 0 else 0.43, 4.8)
    return wave * (0.18 / np.max(np.abs(wave)))


class GameMusic:
    def __init__(self) -> None:
        self.enabled = True
        self._sound: pygame.mixer.Sound | None = None

    def start(self) -> None:
        mixer_format = pygame.mixer.get_init()
        if not self.enabled or mixer_format is None:
            return
        if self._sound is not None and self._sound.get_num_channels():
            return
        try:
            if self._sound is None:
                rate, size, channels = mixer_format
                wave = compose_loop(rate)
                if size == -16:
                    samples = np.rint(wave * 32767).astype(np.int16)
                elif size == 32:
                    samples = wave.astype(np.float32)
                else:
                    return
                if channels > 1:
                    samples = np.repeat(samples[:, None], channels, axis=1)
                self._sound = pygame.sndarray.make_sound(np.ascontiguousarray(samples))
            self._sound.play(loops=-1, fade_ms=15)
        except (pygame.error, ValueError):
            pass  # The game can run without a working mixer.

    def stop(self) -> None:
        if self._sound is not None and pygame.mixer.get_init() is not None:
            self._sound.stop()

    def toggle(self) -> None:
        self.enabled = not self.enabled
        if self.enabled:
            self.start()
        else:
            self.stop()
