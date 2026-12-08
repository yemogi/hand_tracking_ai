from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pygame

from main_screen import NETWORK_MODE, SCREEN_SIZE, TUTORIAL_MODE


TITLE_DELAY_MS = 1000
TITLE_FADE_MS = 230
ART_SIZE = (1672, 941)
START_BUTTON_AREA = pygame.Rect(612, 615, 449, 133)
BUTTON_LABEL_AREA = pygame.Rect(692, 641, 288, 84)
MATCH_MODES = ("1인 대전", "2인 대전", NETWORK_MODE, TUTORIAL_MODE)
STONE_COUNTS = tuple(range(7, 13))
DIFFICULTY_MODE = "1인 대전"  # the only mode played against the computer
DIFFICULTIES = ("하", "중", "상")
# Network match: the host opens a room and picks the stone count; the guest joins with its code.
HOST_ROLE, JOIN_ROLE = "방 만들기", "방 참가"
NETWORK_ROLES = (HOST_ROLE, JOIN_ROLE)


@dataclass(frozen=True)
class MatchChoice:
    mode: str
    stone_count: int | None  # None when joining a network room: the host picks it
    difficulty: str | None = None  # one-player matches only
    host: bool = False  # network matches: True opens a room, False joins one
CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
LABEL_COLOR = (251, 250, 249)
LABEL_OUTLINE_COLOR = (34, 18, 12)
# Search region around the logo in source-image coordinates.
TITLE_MASK_POINTS = (
    (526, 383), (529, 340), (551, 314), (581, 298), (625, 297),
    (659, 312), (674, 298), (700, 294), (727, 306), (738, 332),
    (779, 325), (857, 325), (879, 336), (894, 311), (921, 308),
    (939, 318), (951, 351), (960, 370), (961, 342), (978, 325),
    (1061, 318), (1079, 324), (1101, 310), (1127, 309), (1145, 321),
    (1154, 352), (1153, 499), (1140, 537), (1116, 552), (1091, 551),
    (1069, 537), (1065, 488), (1022, 521), (992, 523), (965, 501),
    (943, 516), (928, 539), (900, 543), (873, 533), (860, 519),
    (833, 520), (815, 509), (791, 512), (766, 500), (741, 479),
    (737, 543), (716, 564), (681, 572), (619, 569), (590, 558),
    (580, 536), (582, 453), (553, 437), (535, 412),
)


def label_outline(ink: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    stroke = cv2.dilate(ink, kernel)
    return cv2.GaussianBlur(stroke, (5, 5), 1.0)


def smooth_button_label(art: np.ndarray) -> None:
    area = BUTTON_LABEL_AREA
    label = art[area.top:area.bottom, area.left:area.right]
    # Recover fractional coverage from the white artwork, including its edge pixels.
    lightness = label.min(axis=2).astype(np.float32)
    ink = np.clip((lightness - 75) / 145, 0, 1)
    ink = cv2.GaussianBlur(ink, (3, 3), 0.55)
    stroke = label_outline(ink)[:, :, None]
    ink = ink[:, :, None]

    outlined = label * (1 - stroke) + np.float32(LABEL_OUTLINE_COLOR) * stroke
    label[:] = np.rint(outlined * (1 - ink) + np.float32(LABEL_COLOR) * ink)


def make_mode_label(font: pygame.font.Font, text: str) -> pygame.Surface:
    glyphs = font.render(text, True, LABEL_COLOR)
    glyphs = glyphs.subsurface(glyphs.get_bounding_rect())
    ink = pygame.surfarray.array_alpha(glyphs).T
    ink = np.pad(ink, 8).astype(np.float32) / 255
    outline = label_outline(ink)

    shadow = pygame.Surface((ink.shape[1], ink.shape[0]), pygame.SRCALPHA)
    shadow.fill(LABEL_OUTLINE_COLOR)
    pygame.surfarray.pixels_alpha(shadow)[:] = np.rint(outline.T * 255).astype(np.uint8)
    shadow.blit(glyphs, (8, 8))
    return shadow.subsurface(shadow.get_bounding_rect()).copy()


def scale_mask_distance(mask: np.ndarray) -> np.ndarray:
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(cv2.bitwise_not(mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance = inside - outside
    distance -= np.sign(distance) * 0.5
    # Smooth the contour itself before sampling coverage at the display resolution.
    distance = cv2.GaussianBlur(distance, (0, 0), 1.7)
    return cv2.resize(distance, SCREEN_SIZE, interpolation=cv2.INTER_LINEAR) * (
        SCREEN_SIZE[0] / ART_SIZE[0]
    )


def style_button(
    source: np.ndarray, distance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # Replace the original frame with a thin, inset line on a clean brown edge.
    vertical = np.linspace(0, 1, source.shape[0], dtype=np.float32)[:, None, None]
    body_edge = (59, 29, 10) + (1 - vertical) ** 1.35 * (101, 63, 35)
    original_weight = np.clip((distance - 14) / 14, 0, 1)[:, :, None]
    body = body_edge * (1 - original_weight) + source * original_weight

    line = np.clip(1.5 - np.abs(distance - 7), 0, 1)[:, :, None]
    normal_gold = (205, 168, 121) - vertical * (43, 39, 31)
    normal = body * (1 - line) + normal_gold * line

    highlights = np.clip((body[:, :, :1] - 35) / 65, 0, 1)
    hover_body = body + highlights * (27, 17, 9)
    hover = hover_body * (1 - line) + np.float32((251, 213, 160)) * line
    return np.rint(normal).astype(np.uint8), np.rint(np.clip(hover, 0, 255)).astype(np.uint8)


def make_title_overlays(
    title_art: pygame.Surface, button_rect: pygame.Rect
) -> tuple[pygame.Surface, pygame.Surface]:
    art = pygame.surfarray.array3d(title_art).transpose(1, 0, 2).copy()
    region = pygame.Surface(ART_SIZE, pygame.SRCALPHA)
    pygame.draw.polygon(region, (255, 255, 255, 255), TITLE_MASK_POINTS)
    mask = pygame.surfarray.array_alpha(region).T.copy()
    # The logo outline is darker than its cast shadow. Discard thin board lines.
    mask[art[:, :, 0] >= 90] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    outlines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(outlines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask.fill(0)
    cv2.drawContours(mask, [c for c in contours if cv2.contourArea(c) > 1000], -1, 255, cv2.FILLED)
    cv2.ellipse(mask, (603, 363), (17, 15), -15, 0, 360, 0, cv2.FILLED)
    title_distance = scale_mask_distance(mask)

    region.fill((0, 0, 0, 0))
    pygame.draw.rect(region, (255, 255, 255, 255), START_BUTTON_AREA, border_radius=43)
    button_distance = scale_mask_distance(pygame.surfarray.array_alpha(region).T)
    coverage = np.clip(0.5 + np.maximum(title_distance, button_distance) / 1.4, 0, 1)

    smooth_button_label(art)
    rgb = cv2.resize(art, SCREEN_SIZE, interpolation=cv2.INTER_CUBIC)
    # Remove baked board colors from the partially covered dark logo edge.
    edge = (title_distance > -0.7) & (title_distance < 2.5)
    original_color_weight = np.clip((title_distance[edge] - 0.6) / 1.9, 0, 1)[:, None]
    rgb[edge] = np.rint(
        rgb[edge] * original_color_weight + np.float32((54, 25, 10)) * (1 - original_color_weight)
    )

    area = button_rect.inflate(4, 4)
    rows = slice(area.top, area.bottom)
    cols = slice(area.left, area.right)
    button, hover_button = style_button(rgb[rows, cols], button_distance[rows, cols])
    rgb[rows, cols] = button
    rgba = np.dstack((rgb, np.rint(coverage * 255).astype(np.uint8)))
    overlay = pygame.image.frombytes(rgba.tobytes(), SCREEN_SIZE, "RGBA").convert_alpha()

    rgba[rows, cols, :3] = hover_button
    hover_overlay = pygame.image.frombytes(rgba.tobytes(), SCREEN_SIZE, "RGBA").convert_alpha()
    return overlay, hover_overlay


class TitleScreen:
    def __init__(self, assets_dir: Path) -> None:
        title_art = pygame.image.load(assets_dir / "alkkagi_bg.png").convert()
        clean_art = pygame.image.load(assets_dir / "alkkagi-intro-background.png").convert()
        self.background = pygame.transform.smoothscale(clean_art, SCREEN_SIZE)
        scale_x = SCREEN_SIZE[0] / ART_SIZE[0]
        scale_y = SCREEN_SIZE[1] / ART_SIZE[1]
        self.button_rect = pygame.Rect(
            round(START_BUTTON_AREA.x * scale_x),
            round(START_BUTTON_AREA.y * scale_y),
            round(START_BUTTON_AREA.width * scale_x),
            round(START_BUTTON_AREA.height * scale_y),
        )
        self.title, self.title_on_hover = make_title_overlays(title_art, self.button_rect)
        self.choosing_mode = False
        self.selected_mode: str | None = None
        self.selected_count: int | None = None  # set while choosing the difficulty
        self.network_role: str | None = None  # set while a network host chooses the stone count
        self.focused_button = 0
        font = pygame.font.SysFont("malgungothic,notosanscjkkr,applegothic", 38, bold=True)
        self.mode_labels = [make_mode_label(font, mode) for mode in MATCH_MODES]
        mode_button = pygame.Rect(0, 0, 390, 112)
        mode_button.center = self.button_rect.center
        self.mode_buttons = [mode_button.move(offset, 0) for offset in (-414, 0, 414)]
        tutorial_button = pygame.Rect(0, 0, 350, 84)
        tutorial_button.midtop = (mode_button.centerx, mode_button.bottom + 18)
        self.mode_buttons.append(tutorial_button)

        self.count_heading = make_mode_label(font, "바둑알 개수 선택")
        self.count_labels = [make_mode_label(font, f"{count}개") for count in STONE_COUNTS]
        count_button = pygame.Rect(0, 0, 280, 78)
        count_button.center = self.button_rect.center
        self.count_buttons = [
            count_button.move(x_offset, y_offset)
            for y_offset in (-12, 80, 172)
            for x_offset in (-152, 152)
        ]

        # Same buttons as the stone count, one per row of that grid.
        self.difficulty_heading = make_mode_label(font, "난이도 선택")
        self.difficulty_labels = [make_mode_label(font, level) for level in DIFFICULTIES]
        self.difficulty_buttons = [count_button.move(0, y_offset) for y_offset in (-12, 80, 172)]

        self.role_heading = make_mode_label(font, "네트워크 대전")
        self.role_labels = [make_mode_label(font, role) for role in NETWORK_ROLES]
        self.role_buttons = self.difficulty_buttons[:len(NETWORK_ROLES)]
        self.started_at = pygame.time.get_ticks()

    def controls_visible(self) -> bool:
        return pygame.time.get_ticks() - self.started_at >= TITLE_DELAY_MS

    def start_requested(self, event: pygame.event.Event) -> bool:
        if not self.controls_visible():
            return False
        if event.type == pygame.KEYDOWN:
            return event.key in CONFIRM_KEYS
        return (
            event.type == pygame.MOUSEBUTTONUP
            and event.button == 1
            and self.button_rect.collidepoint(event.pos)
        )

    def _menu(self) -> tuple[list[pygame.Rect], list[pygame.Surface], pygame.Surface | None]:
        """Buttons, labels and heading of the current menu step."""
        if self.selected_mode is None:
            return self.mode_buttons, self.mode_labels, None
        if self._choosing_role():
            return self.role_buttons, self.role_labels, self.role_heading
        if self.selected_count is None:
            return self.count_buttons, self.count_labels, self.count_heading
        return self.difficulty_buttons, self.difficulty_labels, self.difficulty_heading

    def _choosing_role(self) -> bool:
        return self.selected_mode == NETWORK_MODE and self.network_role is None

    def handle_event(self, event: pygame.event.Event) -> MatchChoice | None:
        """Returns the chosen match once the last menu step is chosen."""
        if not self.choosing_mode:
            if self.start_requested(event):
                self.choosing_mode = True
                self.focused_button = 0
            return None

        buttons = self._menu()[0]
        choosing_difficulty = self.selected_count is not None
        choosing_role = self._choosing_role()
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.selected_mode is None:
                    self.choosing_mode = False
                elif choosing_difficulty:
                    self.focused_button = STONE_COUNTS.index(self.selected_count)
                    self.selected_count = None
                elif self.network_role is not None:
                    self.focused_button = NETWORK_ROLES.index(self.network_role)
                    self.network_role = None
                else:
                    self.focused_button = MATCH_MODES.index(self.selected_mode)
                    self.selected_mode = None
                return None
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = -1 if event.key == pygame.K_LEFT else 1
                self.focused_button = (self.focused_button + step) % len(buttons)
            elif self.selected_mode is None and event.key in (pygame.K_UP, pygame.K_DOWN):
                self.focused_button = MATCH_MODES.index(TUTORIAL_MODE) if event.key == pygame.K_DOWN else 1
            elif self.selected_mode is not None and event.key in (pygame.K_UP, pygame.K_DOWN):
                # The count grid has two columns; the other menus are a single column.
                step = 1 if choosing_difficulty or choosing_role else 2
                step = -step if event.key == pygame.K_UP else step
                self.focused_button = (self.focused_button + step) % len(buttons)
            if event.key not in CONFIRM_KEYS:
                return None
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            for index, rect in enumerate(buttons):
                if rect.collidepoint(event.pos):
                    self.focused_button = index
                    break
            else:
                return None
        else:
            return None

        if self.selected_mode is None:
            if MATCH_MODES[self.focused_button] == TUTORIAL_MODE:
                return MatchChoice(TUTORIAL_MODE, 3)
            self.selected_mode = MATCH_MODES[self.focused_button]
            self.focused_button = 0
            return None
        if choosing_role:
            if NETWORK_ROLES[self.focused_button] == JOIN_ROLE:
                return MatchChoice(NETWORK_MODE, None, host=False)
            self.network_role = HOST_ROLE
            self.focused_button = 0
            return None
        if choosing_difficulty:
            return MatchChoice(self.selected_mode, self.selected_count, DIFFICULTIES[self.focused_button])
        count = STONE_COUNTS[self.focused_button]
        if self.selected_mode == DIFFICULTY_MODE:
            self.selected_count = count
            self.focused_button = DIFFICULTIES.index("중")
            return None
        return MatchChoice(self.selected_mode, count, host=self.selected_mode == NETWORK_MODE)

    def draw(self, screen: pygame.Surface) -> None:
        screen.blit(self.background, (0, 0))
        visible_ms = pygame.time.get_ticks() - self.started_at - TITLE_DELAY_MS
        if visible_ms < 0:
            return

        progress = min(visible_ms / TITLE_FADE_MS, 1.0)
        opacity = round(255 * progress * progress * (3 - 2 * progress))
        mouse_position = pygame.mouse.get_pos()
        hovered = not self.choosing_mode and self.button_rect.collidepoint(mouse_position)
        overlay = self.title_on_hover if hovered else self.title
        overlay.set_alpha(opacity)
        screen.blit(overlay, (0, 0))
        if self.choosing_mode:
            area = self.button_rect.inflate(8, 8)
            screen.blit(self.background, area, area)
            buttons, labels, heading = self._menu()
            if heading is not None:
                heading_rect = heading.get_rect(midbottom=(self.button_rect.centerx, buttons[0].top - 14))
                screen.blit(heading, heading_rect)
            for index, (rect, label) in enumerate(zip(buttons, labels)):
                hovered = rect.collidepoint(mouse_position)
                focused = index == self.focused_button
                highlighted = hovered or focused
                fill = (130, 77, 43) if hovered else (87, 47, 27)
                border = (251, 213, 160) if highlighted else (205, 168, 121)
                pygame.draw.rect(screen, fill, rect, border_radius=30)
                pygame.draw.rect(screen, border, rect.inflate(-10, -10), width=2, border_radius=25)
                screen.blit(label, label.get_rect(center=rect.center))
