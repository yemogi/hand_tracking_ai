"""Full-screen result shown over the board when a single-player match ends.

Victory: golden sunburst, fireworks, confetti cannons and a brass fanfare.
Defeat: the game fades to a cold gray, rain falls, the title drops in letter by letter and droops,
and a sad trombone plays. Draw: a plain title.

Sounds are synthesized with numpy, so no audio files are needed; without an audio device the
screens simply stay silent.
"""
import math
import random

import numpy as np
import pygame


VICTORY, DEFEAT, DRAW = "victory", "defeat", "draw"

TITLE_Y = 380  # center of the big title
CARD_Y = 690  # center of the remaining-stones card, with a clear gap below the subtitle
# The two buttons under the card, pressed like the beginner mode button: point with the index
# finger and rest the pointer on one (the main screen moves the pointer and presses them).
BUTTON_Y = 935  # center of the buttons
BUTTON_SIZE = (330, 104)
BUTTON_GAP = 70
BUTTON_LABELS = {"restart": "다시 시작", "menu": "메뉴로"}
BUTTON_HINT = "검지로 가리켜서 선택"
BUTTON_HINT_Y = BUTTON_Y + BUTTON_SIZE[1] // 2 + 34
BUTTON_HOVER_COLOR = (255, 214, 120)

CONFETTI_COLORS = (
    (255, 94, 98), (255, 200, 61), (84, 214, 131), (76, 163, 255),
    (186, 120, 255), (255, 140, 200), (255, 255, 255),
)
FIREWORK_COLORS = (
    (255, 214, 92), (255, 110, 110), (120, 220, 255), (160, 255, 150), (255, 150, 230), (255, 255, 255),
)
CONFETTI_MAX = 420
RAIN_DROPS = 260

SOUND_VOLUME = 0.55

GLOOM_COLOR = (14, 20, 36)
RAIN_COLOR = (176, 196, 228)
RAIN_BACKGROUND = (30, 36, 52)  # about the color of the gloomy picture the rain falls over


def rain_color(alpha: float) -> tuple[int, int, int]:
    a = min(max(alpha / 255, 0.0), 1.0)
    return tuple(round(b + (r - b) * a) for r, b in zip(RAIN_COLOR, RAIN_BACKGROUND))


# --- small helpers --------------------------------------------------------------------------------

def ease_out_back(t: float) -> float:
    """Overshoots a little and settles: a "pop"."""
    c1 = 1.70158
    return 1 + (c1 + 1) * (t - 1) ** 3 + c1 * (t - 1) ** 2


def ease_out_cubic(t: float) -> float:
    return 1 - (1 - t) ** 3


def progress(now: float, start: float, duration: float) -> float:
    return min(max((now - start) / duration, 0.0), 1.0)


def render_title(
    font: pygame.font.Font, text: str, top: tuple, bottom: tuple, outline: tuple, outline_px: int
) -> pygame.Surface:
    """Text with a vertical color gradient, a thick outline and a drop shadow."""
    glyphs = font.render(text, True, (255, 255, 255))
    width, height = glyphs.get_size()
    gradient = pygame.Surface((width, height))
    blend = np.linspace(0, 1, height)[None, :, None]
    pygame.surfarray.pixels3d(gradient)[:] = np.rint(
        np.float32(top) * (1 - blend) + np.float32(bottom) * blend
    ).astype(np.uint8)
    glyphs.blit(gradient, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

    shadow_drop = outline_px + 4
    pad = outline_px + 2
    surface = pygame.Surface((width + 2 * pad, height + 2 * pad + shadow_drop), pygame.SRCALPHA)
    shadow = font.render(text, True, (0, 0, 0))
    stroke = font.render(text, True, outline)
    offsets = [
        (round(outline_px * math.cos(a)), round(outline_px * math.sin(a)))
        for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ]
    shadow.set_alpha(90)
    for dx, dy in offsets:
        surface.blit(shadow, (pad + dx, pad + dy + shadow_drop))
    for dx, dy in offsets:
        surface.blit(stroke, (pad + dx, pad + dy))
    surface.blit(glyphs, (pad, pad))
    return surface


def radial_glow(radius: int, color: tuple, opacity: int) -> pygame.Surface:
    size = 2 * radius
    offset = (np.arange(size) - radius + 0.5) / radius
    distance = np.hypot(offset[:, None], offset[None, :])
    glow = pygame.Surface((size, size), pygame.SRCALPHA)
    glow.fill(color)
    pygame.surfarray.pixels_alpha(glow)[:] = np.rint(np.clip(1 - distance, 0, 1) ** 2 * opacity).astype(np.uint8)
    return glow


def vignette(size: tuple[int, int], opacity: int) -> pygame.Surface:
    width, height = size
    x = (np.arange(width) - width / 2) / (width / 2)
    y = (np.arange(height) - height / 2) / (height / 2)
    distance = np.hypot(x[:, None], y[None, :] * 0.9)
    shade = pygame.Surface(size, pygame.SRCALPHA)
    shade.fill((0, 0, 0))
    pygame.surfarray.pixels_alpha(shade)[:] = np.rint(
        np.clip((distance - 0.45) / 0.85, 0, 1) ** 1.6 * opacity
    ).astype(np.uint8)
    return shade


def star_points(center: tuple[float, float], radius: float, angle: float) -> list[tuple[float, float]]:
    """A four-pointed sparkle."""
    points = []
    for i in range(8):
        r = radius if i % 2 == 0 else radius * 0.28
        a = angle + i * math.pi / 4
        points.append((center[0] + r * math.cos(a), center[1] + r * math.sin(a)))
    return points


# --- sound synthesis ------------------------------------------------------------------------------

NOTE_INDEX = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "G#": -1, "A": 0, "A#": 1, "B": 2}


def note(name: str) -> float:
    """'C5' -> frequency in Hz."""
    pitch, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((NOTE_INDEX[pitch] + 12 * (octave - 4)) / 12)


def brass(
    rate: int, freq: float, duration: float, *, glide_to: float | None = None, vibrato: float = 0.0,
    wah: bool = False, brightness: float = 0.75, harmonics: int = 9,
) -> np.ndarray:
    """A brass-like note: harmonics whose brightness swells with the attack (or opens and closes,
    for a muted "wah"), with optional pitch glide and vibrato."""
    t = np.arange(int(rate * duration)) / rate
    freqs = np.full_like(t, freq)
    if glide_to is not None:
        freqs = freq * (glide_to / freq) ** (t / duration)
    if vibrato:
        depth = vibrato * np.clip(t / (duration * 0.5), 0, 1)  # vibrato grows as the note is held
        freqs = freqs * (1 + depth * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(freqs) / rate

    attack = np.clip(t / 0.035, 0, 1)
    release = np.clip((duration - t) / 0.09, 0, 1)
    envelope = attack * release
    if wah:
        bright = 0.18 + 0.62 * np.sin(np.pi * np.clip(t / duration, 0, 1)) ** 0.7
    else:
        bright = brightness * (0.55 + 0.45 * attack)
    wave = sum(np.sin(k * phase) * bright ** (k - 1) / k for k in range(1, harmonics + 1))
    return wave * envelope


def crash(rate: int, duration: float, seed: int = 7) -> np.ndarray:
    """A cymbal crash: bright noise with a long decay."""
    noise = np.random.default_rng(seed).standard_normal(int(rate * duration))
    bright = np.diff(noise, prepend=0.0)  # high-pass: keep the sizzle
    t = np.arange(len(noise)) / rate
    return bright * np.exp(-t * 2.6) * 0.35


def mix(rate: int, total: float, parts: list[tuple[float, np.ndarray, float]]) -> np.ndarray:
    out = np.zeros(int(rate * total))
    for start, wave, gain in parts:
        begin = int(rate * start)
        end = min(begin + len(wave), len(out))
        out[begin:end] += wave[: end - begin] * gain
    return out / max(float(np.abs(out).max()), 1e-9)


def fanfare(rate: int) -> np.ndarray:
    melody = [  # (start s, note, duration s)
        (0.00, "G4", 0.11), (0.13, "G4", 0.11), (0.26, "G4", 0.11), (0.39, "C5", 0.50),
        (0.95, "G4", 0.14), (1.11, "C5", 0.14), (1.27, "E5", 0.14), (1.43, "G5", 0.30), (1.78, "E5", 0.14),
    ]
    parts = [(start, brass(rate, note(n), d), 1.0) for start, n, d in melody]
    parts.append((0.39, brass(rate, note("C4"), 0.5, brightness=0.6), 0.6))
    parts.append((1.43, brass(rate, note("C4"), 0.3, brightness=0.6), 0.5))
    final = 1.94
    for name, gain in (("C5", 0.8), ("E5", 0.7), ("G5", 0.7), ("C6", 0.55), ("C3", 0.7), ("G3", 0.6)):
        parts.append((final, brass(rate, note(name), 1.5, vibrato=0.006), gain))
    parts.append((final, crash(rate, 1.6), 1.0))
    return mix(rate, final + 1.65, parts)


def sad_trombone(rate: int) -> np.ndarray:
    parts = [
        (0.00, brass(rate, note("D4"), 0.46, wah=True, harmonics=7), 1.0),
        (0.55, brass(rate, note("C#4"), 0.46, wah=True, harmonics=7), 1.0),
        (1.10, brass(rate, note("C4"), 0.46, wah=True, harmonics=7), 1.0),
        (1.65, brass(rate, note("B3"), 1.9, glide_to=note("A#3"), vibrato=0.022, brightness=0.55, harmonics=7), 1.0),
    ]
    return mix(rate, 3.6, parts)


_sound_cache: dict[str, pygame.mixer.Sound | None] = {}


def result_sound(outcome: str) -> pygame.mixer.Sound | None:
    """The outcome's sound for the current mixer, or None when there is no audio."""
    if outcome in _sound_cache:
        return _sound_cache[outcome]
    sound = None
    synth = {VICTORY: fanfare, DEFEAT: sad_trombone}.get(outcome)
    try:
        if synth is not None and pygame.mixer.get_init():
            rate, size, channels = pygame.mixer.get_init()
            wave = synth(rate) * SOUND_VOLUME
            if size == -16:
                samples = np.rint(wave * 32767).astype(np.int16)
            elif size == 32:
                samples = wave.astype(np.float32)
            else:
                raise pygame.error(f"unsupported mixer format {size}")
            if channels > 1:
                samples = np.repeat(samples[:, None], channels, axis=1)
            sound = pygame.sndarray.make_sound(np.ascontiguousarray(samples))
    except (pygame.error, ValueError):
        sound = None
    _sound_cache[outcome] = sound
    return sound


# --- particles ------------------------------------------------------------------------------------

class Confetti:
    __slots__ = ("x", "y", "vx", "vy", "angle", "spin", "flip", "flip_speed", "sway", "w", "h", "color")

    def __init__(self, rng: random.Random, x: float, y: float, vx: float, vy: float) -> None:
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.angle = rng.uniform(0, 2 * math.pi)
        self.spin = rng.uniform(-6, 6)
        self.flip = rng.uniform(0, 2 * math.pi)
        self.flip_speed = rng.uniform(5, 11)
        self.sway = rng.uniform(0, 2 * math.pi)
        self.w = rng.uniform(9, 15)
        self.h = rng.uniform(14, 24)
        self.color = rng.choice(CONFETTI_COLORS)

    def update(self, dt: float) -> None:
        drag = math.exp(-1.7 * dt)  # paper slows down fast and then floats
        self.vx *= drag
        self.vy = self.vy * drag + 620 * dt
        self.sway += dt * 3
        self.x += (self.vx + 60 * math.sin(self.sway)) * dt
        self.y += self.vy * dt
        self.angle += self.spin * dt
        self.flip += self.flip_speed * dt

    def draw(self, screen: pygame.Surface) -> None:
        tumble = math.cos(self.flip)
        half_w, half_h = self.w / 2, self.h / 2 * max(abs(tumble), 0.12)
        c, s = math.cos(self.angle), math.sin(self.angle)
        corners = [
            (self.x + dx * c - dy * s, self.y + dx * s + dy * c)
            for dx, dy in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))
        ]
        shade = 1.0 if tumble > 0 else 0.68  # the back of the paper is in shadow
        color = tuple(round(v * shade) for v in self.color)
        pygame.draw.polygon(screen, color, corners)


class Firework:
    """A rocket that climbs to its target and bursts into falling sparks."""

    RISE_TIME = 0.55

    def __init__(self, rng: random.Random, start: float, target: tuple[float, float], screen_height: int) -> None:
        self.start = start
        self.origin = (target[0] + rng.uniform(-80, 80), screen_height + 10)
        self.target = target
        self.color = rng.choice(FIREWORK_COLORS)
        self.sparks: list[list[float]] = []  # x, y, vx, vy, life, max life
        self.burst_time: float | None = None
        self.rng = rng

    @property
    def done(self) -> bool:
        return self.burst_time is not None and not self.sparks

    def update(self, now: float, dt: float) -> None:
        if self.burst_time is None:
            if now - self.start >= self.RISE_TIME:
                self.burst_time = now
                count = self.rng.randint(70, 100)
                for i in range(count):
                    angle = 2 * math.pi * i / count + self.rng.uniform(-0.05, 0.05)
                    speed = self.rng.uniform(230, 430)
                    life = self.rng.uniform(1.0, 1.6)
                    self.sparks.append([*self.target, math.cos(angle) * speed, math.sin(angle) * speed, life, life])
            return
        drag = math.exp(-2.2 * dt)
        for spark in self.sparks:
            spark[2] *= drag
            spark[3] = spark[3] * drag + 160 * dt
            spark[0] += spark[2] * dt
            spark[1] += spark[3] * dt
            spark[4] -= dt
        self.sparks = [s for s in self.sparks if s[4] > 0]

    def draw(self, layer: pygame.Surface, now: float) -> None:
        """Draws on a black layer that is added onto the screen, so sparks glow."""
        if self.burst_time is None:
            t = ease_out_cubic(progress(now, self.start, self.RISE_TIME))
            x = self.origin[0] + (self.target[0] - self.origin[0]) * t
            y = self.origin[1] + (self.target[1] - self.origin[1]) * t
            for i in range(6):
                back = i * 0.035
                tb = ease_out_cubic(progress(now - back, self.start, self.RISE_TIME))
                px = self.origin[0] + (self.target[0] - self.origin[0]) * tb
                py = self.origin[1] + (self.target[1] - self.origin[1]) * tb
                fade = 1 - i / 6
                pygame.draw.circle(layer, tuple(round(v * fade * 0.8) for v in (255, 220, 160)), (px, py), 3 - i // 3)
            pygame.draw.circle(layer, (255, 240, 200), (x, y), 4)
            return
        flash = 1 - progress(now, self.burst_time, 0.18)
        if flash > 0:
            pygame.draw.circle(layer, tuple(round(v * flash * 0.45) for v in self.color), self.target, 70)
        for x, y, vx, vy, life, max_life in self.sparks:
            fade = (life / max_life) ** 1.4
            hot = min(1.0, 0.35 + (1 - life / max_life) * 3)  # white-hot at first, then its color
            color = tuple(round((255 * (1 - hot) + c * hot) * fade) for c in self.color)
            pygame.draw.line(layer, color, (x, y), (x - vx * 0.045, y - vy * 0.045), 3)


# --- the screen -----------------------------------------------------------------------------------

class ResultScreen:
    def __init__(
        self,
        outcome: str,
        screen_size: tuple[int, int],
        fonts: str,
        counts: dict[str, int],
        stone_images: dict[str, pygame.Surface],
        difficulty: str | None = None,
        winner: str | None = None,  # two players: the winning side ("흑돌"/"백돌") for a VICTORY
        opponent: str = "컴퓨터",  # who was beaten, in the VICTORY subtitle of a one-player match
    ) -> None:
        self.outcome = outcome
        self.size = screen_size
        self.start = None  # set on the first draw, so the animation starts when it is first seen
        self.last = None
        self.rng = random.Random()
        width, height = screen_size
        self.center_x = width // 2

        title_font = pygame.font.SysFont(fonts, 210, bold=True)
        subtitle_font = pygame.font.SysFont(fonts, 50, bold=True)
        card_font = pygame.font.SysFont(fonts, 40, bold=True)
        button_font = pygame.font.SysFont(fonts, 40, bold=True)
        hint_font = pygame.font.SysFont(fonts, 24, bold=True)

        if outcome == VICTORY:
            title = f"{winner} 승리!" if winner else "승리!"
            self.title = render_title(title_font, title, (255, 246, 196), (255, 170, 40), (92, 44, 8), 9)
            if winner:
                against = f"{winner}이 이겼어요!"
            else:
                against = f"난이도 {difficulty} {opponent}를 이겼어요!" if difficulty else f"{opponent}를 이겼어요!"
            subtitle, subtitle_color = f"축하합니다!  {against}", (255, 240, 205)
            self.backdrop_color, self.backdrop_alpha = (40, 18, 4), 165
            self.glow = radial_glow(560, (255, 196, 80), 150)
            self.confetti: list[Confetti] = []
            self.fireworks: list[Firework] = []
            self.next_firework = 0.35
            self.light_layer = pygame.Surface(screen_size)  # rays and fireworks, added onto the screen
            self.sparkles = [
                (self.rng.uniform(-430, 430), self.rng.uniform(-150, 150), self.rng.uniform(0, 6.3), self.rng.uniform(9, 20))
                for _ in range(14)
            ]
            self._fire_cannons()
        elif outcome == DEFEAT:
            self.letters = [
                render_title(title_font, ch, (214, 222, 238), (112, 124, 152), (24, 30, 46), 8) for ch in "패배"
            ]
            dot_font = pygame.font.SysFont(fonts, 150, bold=True)
            self.dot = render_title(dot_font, ".", (190, 198, 216), (112, 124, 152), (24, 30, 46), 6)
            subtitle, subtitle_color = "아쉽네요...  다음엔 꼭 이길 수 있을 거예요", (170, 180, 202)
            # The game as it was when it ended, and the same picture drained of color and darkened;
            # made on the first draw. The game stays frozen underneath while the rain falls.
            self.frozen: pygame.Surface | None = None
            self.gloomy: pygame.Surface | None = None
            self.vignette = vignette(screen_size, 235)
            self.drops = [self._new_drop(initial=True) for _ in range(RAIN_DROPS)]
            self.ripples: list[list[float]] = []  # x, y, age
        else:
            self.title = render_title(title_font, "무승부", (250, 236, 210), (196, 160, 112), (52, 30, 18), 8)
            subtitle, subtitle_color = "막상막하! 한 판 더 해 볼까요?", (240, 225, 200)
            self.backdrop_color, self.backdrop_alpha = (22, 12, 6), 170

        if outcome != DEFEAT:
            self.backdrop = pygame.Surface(screen_size)
            self.backdrop.fill(self.backdrop_color)
        self.subtitle = render_title(subtitle_font, subtitle, subtitle_color, subtitle_color, (20, 12, 8), 3)
        cold = outcome == DEFEAT
        self.button_text = {
            name: button_font.render(label, True, (214, 222, 238) if cold else (255, 238, 208))
            for name, label in BUTTON_LABELS.items()
        }
        self.hint = hint_font.render(BUTTON_HINT, True, (150, 162, 186) if cold else (220, 190, 150))
        self.restart_enabled = True  # off once a network opponent has left
        self.hovered: str | None = None  # the button the pointer rests on, set by the main screen
        self.buttons_ready = False  # the buttons have fully appeared and may be pressed
        self.card = self._make_card(card_font, counts, stone_images)

        self.sound = result_sound(outcome)
        self.sound_started = False

    # --- setup ------------------------------------------------------------------------------------

    def _make_card(self, font: pygame.font.Font, counts: dict[str, int], stones: dict[str, pygame.Surface]) -> pygame.Surface:
        cold = self.outcome == DEFEAT
        fill = (26, 32, 46, 220) if cold else (52, 28, 14, 225)
        border = (110, 124, 150) if cold else (214, 160, 92)
        text_color = (196, 204, 222) if cold else (255, 238, 208)
        label = font.render("남은 돌", True, text_color)
        items: list[pygame.Surface] = [label]
        for side in ("흑돌", "백돌"):
            stone = pygame.transform.grayscale(stones[side]) if cold else stones[side]
            number = font.render(str(counts.get(side, 0)), True, text_color)
            item = pygame.Surface((stone.get_width() + 6 + number.get_width(), max(stone.get_height(), number.get_height())), pygame.SRCALPHA)
            item.blit(stone, stone.get_rect(midleft=(0, item.get_height() // 2)))
            item.blit(number, number.get_rect(midleft=(stone.get_width() + 6, item.get_height() // 2)))
            items.append(item)
        gap = 44
        width = sum(i.get_width() for i in items) + gap * (len(items) - 1) + 80
        height = 96
        card = pygame.Surface((width, height), pygame.SRCALPHA)
        pygame.draw.rect(card, fill, card.get_rect(), border_radius=26)
        pygame.draw.rect(card, border, card.get_rect(), width=3, border_radius=26)
        x = 40
        for item in items:
            card.blit(item, item.get_rect(midleft=(x, height // 2)))
            x += item.get_width() + gap
        return card

    def _fire_cannons(self) -> None:
        """Two bursts of confetti from the bottom corners, aimed up and inward."""
        width, height = self.size
        for side in (-1, 1):
            x = width / 2 + side * (width / 2 + 10)
            for _ in range(130):
                angle = math.radians(self.rng.uniform(52, 78))
                speed = self.rng.uniform(1100, 1900)
                vx = -side * math.cos(angle) * speed
                vy = -math.sin(angle) * speed
                self.confetti.append(Confetti(self.rng, x, height + 10, vx, vy))

    def _new_drop(self, initial: bool = False) -> list[float]:
        width, height = self.size
        speed = self.rng.uniform(1100, 1700)
        y = self.rng.uniform(-height, height) if initial else self.rng.uniform(-200, -20)
        ground = self.rng.uniform(height * 0.55, height + 40)
        return [self.rng.uniform(-200, width), y, speed, self.rng.uniform(18, 42), self.rng.uniform(70, 150), ground]

    def buttons(self) -> dict[str, pygame.Rect]:
        """The buttons on screen, by name ("restart", "menu"), side by side and centered."""
        names = ["restart", "menu"] if self.restart_enabled else ["menu"]
        width = len(names) * BUTTON_SIZE[0] + (len(names) - 1) * BUTTON_GAP
        left = self.center_x - width // 2
        rects = {}
        for index, name in enumerate(names):
            rect = pygame.Rect((0, 0), BUTTON_SIZE)
            rect.midleft = (left + index * (BUTTON_SIZE[0] + BUTTON_GAP), BUTTON_Y)
            rects[name] = rect
        return rects

    # --- per frame --------------------------------------------------------------------------------

    def draw(self, screen: pygame.Surface, now: float) -> None:
        if self.start is None:
            self.start = self.last = now
        if not self.sound_started:
            self.sound_started = True
            if self.sound is not None:
                self.sound.play()
        dt = min(now - self.last, 0.05)
        self.last = now
        t = now - self.start
        if self.outcome == VICTORY:
            self._draw_victory(screen, t, dt)
        elif self.outcome == DEFEAT:
            self._draw_defeat(screen, t, dt)
        else:
            self._draw_draw(screen, t)

    def close(self) -> None:
        if self.sound is not None:
            self.sound.stop()

    def _draw_backdrop(self, screen: pygame.Surface, t: float) -> None:
        self.backdrop.set_alpha(round(self.backdrop_alpha * progress(t, 0, 0.4)))
        screen.blit(self.backdrop, (0, 0))

    def _draw_footer(self, screen: pygame.Surface, t: float, reveal: float) -> None:
        """The subtitle, the remaining-stones card and the buttons, revealed from `reveal` seconds."""
        appear = ease_out_cubic(progress(t, reveal, 0.6))
        if appear <= 0:
            return
        subtitle = self.subtitle.copy()
        subtitle.set_alpha(round(255 * appear))
        screen.blit(subtitle, subtitle.get_rect(center=(self.center_x, 560 + 30 * (1 - appear))))
        card_appear = ease_out_cubic(progress(t, reveal + 0.3, 0.6))
        if card_appear > 0:
            card = self.card.copy()
            card.set_alpha(round(255 * card_appear))
            screen.blit(card, card.get_rect(center=(self.center_x, CARD_Y + 30 * (1 - card_appear))))
        button_appear = progress(t, reveal + 0.9, 0.5)
        self.buttons_ready = button_appear >= 1
        if button_appear > 0:
            self._draw_buttons(screen, button_appear)
            blink = 0.65 + 0.35 * math.sin((t - reveal) * 3.2)
            hint = self.hint.copy()
            hint.set_alpha(round(255 * button_appear * blink))
            screen.blit(hint, hint.get_rect(center=(self.center_x, BUTTON_HINT_Y)))

    def _draw_buttons(self, screen: pygame.Surface, appear: float) -> None:
        cold = self.outcome == DEFEAT
        for name, rect in self.buttons().items():
            hovered = name == self.hovered
            if cold:
                fill = (52, 62, 84, 245) if hovered else (26, 32, 46, 230)
                border = (200, 212, 236) if hovered else (110, 124, 150)
            else:
                fill = (110, 62, 32, 245) if hovered else (52, 28, 14, 230)
                border = BUTTON_HOVER_COLOR if hovered else (214, 160, 92)
            button = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(button, fill, button.get_rect(), border_radius=26)
            pygame.draw.rect(button, border, button.get_rect(), width=4 if hovered else 3, border_radius=26)
            text = self.button_text[name]
            button.blit(text, text.get_rect(center=button.get_rect().center))
            button.set_alpha(round(255 * appear))
            screen.blit(button, rect.move(0, round(20 * (1 - appear))))

    # --- victory ----------------------------------------------------------------------------------

    def _draw_victory(self, screen: pygame.Surface, t: float, dt: float) -> None:
        width, height = self.size
        self._draw_backdrop(screen, t)

        # Slowly turning sunburst behind the title and fireworks, all added onto the screen so they glow.
        self.light_layer.fill((0, 0, 0))
        rays_alpha = progress(t, 0.2, 0.8)
        if rays_alpha > 0:
            cx, cy = self.center_x, TITLE_Y
            reach = 1500
            turn = t * 0.22
            for i in range(16):
                a = turn + i * 2 * math.pi / 16
                half = math.pi / 16 * 0.55
                points = [(cx, cy), (cx + reach * math.cos(a - half), cy + reach * math.sin(a - half)),
                          (cx + reach * math.cos(a + half), cy + reach * math.sin(a + half))]
                pygame.draw.polygon(self.light_layer, tuple(round(v * 0.16 * rays_alpha) for v in (255, 214, 120)), points)

        if t >= self.next_firework:
            self.next_firework = t + (self.rng.uniform(0.35, 0.75) if t < 6 else self.rng.uniform(0.9, 1.6))
            target = (self.rng.uniform(180, width - 180), self.rng.uniform(110, 470))
            self.fireworks.append(Firework(self.rng, self.start + t, target, height))
        now = self.start + t
        for firework in self.fireworks:
            firework.update(now, dt)
        self.fireworks = [f for f in self.fireworks if not f.done]
        for firework in self.fireworks:
            firework.draw(self.light_layer, now)
        screen.blit(self.light_layer, (0, 0), special_flags=pygame.BLEND_ADD)
        self.glow.set_alpha(round(255 * rays_alpha * (0.85 + 0.15 * math.sin(t * 2.4))))
        screen.blit(self.glow, self.glow.get_rect(center=(self.center_x, TITLE_Y)))

        # The title pops in, then breathes.
        pop = progress(t, 0.15, 0.7)
        if pop > 0:
            scale = max(ease_out_back(pop), 0.05) * (1 + 0.035 * math.sin(max(t - 0.85, 0) * 3.4))
            title = pygame.transform.smoothscale_by(self.title, scale)
            screen.blit(title, title.get_rect(center=(self.center_x, TITLE_Y)))
            for dx, dy, phase, size in self.sparkles:
                twinkle = math.sin(t * 4 + phase)
                if twinkle > 0:
                    center = (self.center_x + dx * scale, TITLE_Y + dy * scale)
                    radius = size * twinkle * pop
                    pygame.draw.polygon(screen, (255, 250, 220), star_points(center, radius, t * 1.5 + phase))

        self._draw_footer(screen, t, 0.7)

        # Confetti: the corner cannons, then a steady fall from the top.
        if t > 0.6 and len(self.confetti) < CONFETTI_MAX:
            for _ in range(np.random.poisson(45 * dt)):
                self.confetti.append(Confetti(self.rng, self.rng.uniform(0, width), -20, self.rng.uniform(-60, 60), self.rng.uniform(60, 160)))
        for piece in self.confetti:
            piece.update(dt)
        self.confetti = [p for p in self.confetti if p.y < height + 40 and -80 < p.x < width + 80]
        for piece in self.confetti:
            piece.draw(screen)

    # --- defeat -----------------------------------------------------------------------------------

    def _draw_defeat(self, screen: pygame.Surface, t: float, dt: float) -> None:
        width, height = self.size
        # The colors drain out of the frozen game, then everything goes cold and dark.
        if self.frozen is None:
            self.frozen = screen.copy()
            self.gloomy = pygame.transform.grayscale(self.frozen)
            gloom = pygame.Surface(self.size, pygame.SRCALPHA)
            gloom.fill((*GLOOM_COLOR, 150))
            self.gloomy.blit(gloom, (0, 0))
            self.gloomy.blit(self.vignette, (0, 0))
        fade = ease_out_cubic(progress(t, 0, 1.8))
        if fade < 1:
            screen.blit(self.frozen, (0, 0))
            self.gloomy.set_alpha(round(255 * fade))
        else:
            self.gloomy.set_alpha(None)
        screen.blit(self.gloomy, (0, 0))

        # Rain, getting heavier, with ripples where drops land near the bottom. Drawn straight on the
        # screen in a color already mixed with the dark background, as if it were see-through.
        intensity = progress(t, 0.3, 2.0)
        visible = int(len(self.drops) * intensity)
        for i, drop in enumerate(self.drops):
            drop[1] += drop[2] * dt
            drop[0] += drop[2] * 0.16 * dt
            if drop[1] >= drop[5]:
                if i < visible and drop[5] > height * 0.8 and self.rng.random() < 0.35:
                    self.ripples.append([drop[0], drop[5], 0.0])
                drop[:] = self._new_drop()
            if i < visible:
                x, y, speed, length, alpha = drop[:5]
                tail = (x - length * 0.16, y - length)
                pygame.draw.line(screen, rain_color(alpha * fade), tail, (x, y), 2)
        for ripple in self.ripples:
            ripple[2] += dt
            age = min(ripple[2] / 0.6, 1.0)
            radius = 4 + 34 * age
            rect = pygame.Rect(0, 0, radius * 2, radius * 0.6)
            rect.center = (ripple[0], ripple[1])
            pygame.draw.ellipse(screen, rain_color(75 * (1 - age)), rect, 1)
        self.ripples = [r for r in self.ripples if r[2] < 0.6]

        # The letters drop in one by one, land heavily, then slowly droop; the dots trail after.
        gap = 6
        parts = [*self.letters, self.dot, self.dot, self.dot]
        total = sum(p.get_width() for p in parts) - gap * (len(parts) - 1)
        x = self.center_x - total / 2
        sink = 14 * ease_out_cubic(progress(t, 2.0, 4.0))
        for i, part in enumerate(parts):
            is_dot = i >= len(self.letters)
            land = 0.5 + 0.35 * i if not is_dot else 1.6 + 0.55 * (i - len(self.letters))
            if t >= land - 0.4:
                drop = progress(t, land - 0.4, 0.4)
                y = TITLE_Y - 320 * (1 - drop**2)  # falls, speeding up
                y += sink + (0 if is_dot else 8 * math.sin(max(t - land, 0) * 0.9 + i))
                image = part
                if not is_dot:
                    squash = 1 - 0.12 * math.exp(-max(t - land, 0) * 9) * (drop >= 1)
                    droop = (-1 if i == 0 else 1) * 5 * ease_out_cubic(progress(t, land + 0.3, 3.0))
                    image = pygame.transform.rotozoom(part, droop + 1.5 * math.sin(t * 0.8 + i), 1)
                    if squash < 0.999:
                        image = pygame.transform.smoothscale(image, (image.get_width(), round(image.get_height() * squash)))
                if is_dot:
                    rect = image.get_rect(midbottom=(x + part.get_width() / 2, y + self.letters[0].get_height() / 2))
                else:
                    rect = image.get_rect(center=(x + part.get_width() / 2, y))
                image = image.copy()
                image.set_alpha(round(255 * min(drop * 2, 1)))
                screen.blit(image, rect)
            x += part.get_width() - gap

        self._draw_footer(screen, t, 2.4)

    # --- draw -------------------------------------------------------------------------------------

    def _draw_draw(self, screen: pygame.Surface, t: float) -> None:
        self._draw_backdrop(screen, t)
        pop = progress(t, 0.1, 0.6)
        if pop > 0:
            title = pygame.transform.smoothscale_by(self.title, max(ease_out_back(pop), 0.05))
            screen.blit(title, title.get_rect(center=(self.center_x, TITLE_Y)))
        self._draw_footer(screen, t, 0.6)
