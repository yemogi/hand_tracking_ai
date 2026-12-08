"""Short synthesized effects for live stone physics."""

from functools import lru_cache

import numpy as np
import pygame


@lru_cache(maxsize=64)
def _sound(effect: str, level: int, mixer_format: tuple[int, int, int], power_shot: bool) -> pygame.mixer.Sound:
    rate, size, channels = mixer_format
    strength = level / 10
    pitch = 0.86 + 0.32 * strength
    duration = {"collision": 0.065, "fall": 0.22, "flick": 0.09}[effect]
    t = np.arange(round(duration * rate)) * pitch / rate
    noise = np.random.default_rng(731).uniform(-1, 1, len(t))

    if effect == "collision":
        wave = np.exp(-95 * t) * (0.56 * np.sin(2 * np.pi * 2150 * t)
                                  + 0.27 * np.sin(2 * np.pi * 3570 * t))
        wave += 0.3 * noise * np.exp(-310 * t)
    elif effect == "fall":
        # A short edge tick followed by a low, hollow landing sound.
        wave = 0.24 * np.sin(2 * np.pi * 1350 * t) * np.exp(-140 * t)
        landing = np.maximum(t - 0.067, 0)
        wave += np.exp(-34 * landing) * (0.65 * np.sin(2 * np.pi * 143 * landing)
                                        + 0.19 * np.sin(2 * np.pi * 369 * landing))
    else:
        # A dry finger snap with a lower body than the glassy stone collision.
        wave = 0.55 * noise * np.exp(-205 * t)
        wave += 0.5 * np.sin(2 * np.pi * (710 * t - 3100 * t**2)) * np.exp(-76 * t)

    envelope = np.clip(t / 0.001, 0, 1) * np.linspace(1, 0, len(t))
    wave *= envelope
    if power_shot and effect in ("collision", "flick"):
        if effect == "collision":
            # Lower stone clack followed by a short, bright ring.
            alternate = np.exp(-105 * t) * (0.7 * np.sin(2 * np.pi * 920 * t)
                                            + 0.3 * np.sin(2 * np.pi * 1680 * t))
            alternate += 0.22 * np.sin(2 * np.pi * 2940 * t) * np.exp(-49 * t)
        else:
            # A sharp crack with a downward pitch sweep and a short air tail.
            alternate = 0.65 * noise * np.exp(-82 * t)
            alternate += 0.5 * np.sin(2 * np.pi * (1420 * t - 7200 * t**2)) * np.exp(-95 * t)
        alternate *= envelope
        wave = alternate * (np.max(np.abs(wave)) / np.max(np.abs(alternate)))
    wave *= 0.08 + 0.48 * strength
    wave = np.clip(wave, -1, 1)
    if size == -16:
        samples = np.rint(wave * 32767).astype(np.int16)
    elif size == 32:
        samples = wave.astype(np.float32)
    else:
        raise ValueError(f"Unsupported mixer format {size}")
    if channels > 1:
        samples = np.repeat(samples[:, None], channels, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(samples))


def play_stone_sound(effect: str, speed_m: float, *, power_shot: bool = False) -> None:
    """Quantizes impact speed to reusable pitch and volume variants."""
    mixer_format = pygame.mixer.get_init()
    if mixer_format is None or not np.isfinite(speed_m):
        return
    strength = min(max(speed_m / 2.4, 0.0), 1.0) ** 0.55
    try:
        _sound(effect, round(strength * 10), mixer_format, power_shot).play()
    except (pygame.error, ValueError):
        pass  # Audio is optional when the mixer cannot play the effect.
