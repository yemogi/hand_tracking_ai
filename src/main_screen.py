from pathlib import Path

import cv2
import numpy as np
import pygame


SCREEN_SIZE = (1920, 1080)
BOARD_SIZE = 930
BOARD_RENDER_SIZE = BOARD_SIZE * 2
BOARD_CORNERS = ((626, 9), (1040, 10), (1050, 444), (614, 444))
# Measured along the existing grid after the reference board is rectified.
GRID_COLUMN_Y = (30, 465, 889)
GRID_ROW_X = (32, 465, 898)
GRID_COLUMNS = (
    (92, 155, 218, 281, 343, 405, 467, 529, 591, 653, 716, 777, 839),
    (96, 159, 222, 284, 346, 407, 469, 531, 592, 654, 716, 778, 838),
    (99, 162, 225, 286, 348, 408, 470, 531, 593, 654, 716, 777, 837),
)
GRID_ROWS = (
    (91, 152, 213, 274, 336, 398, 457, 517, 577, 639, 700, 762, 824),
    (91, 151, 214, 274, 335, 396, 456, 516, 576, 638, 700, 763, 824),
    (91, 151, 212, 273, 335, 396, 455, 515, 576, 638, 700, 762, 824),
)
GRID_DOTS = (
    (157, 214), (468, 214), (716, 214),
    (159, 457), (469, 456), (716, 456), (777, 456),
    (161, 699), (162, 762), (470, 762), (716, 762),
)
# Rows ordered from the center of the board toward the player's edge.
STONE_FORMATIONS = {
    7: (3, 4),
    8: (3, 5),
    9: (4, 5),
    10: (3, 4, 3),
    11: (3, 5, 3),
    12: (4, 5, 3),
}
STONE_RADIUS = 25
STONE_CROPS = {
    "백돌": (242, 249, 24),
    "흑돌": (1464, 272, 21),
}


def restore_board_grid(board: np.ndarray) -> np.ndarray:
    columns = [list(zip(x, GRID_COLUMN_Y)) for x in zip(*GRID_COLUMNS)]
    rows = [list(zip(GRID_ROW_X, y)) for y in zip(*GRID_ROWS)]
    lines = [np.array(line, dtype=np.int32) for line in columns + rows]

    # Remove the soft strokes before drawing their replacements, so no fringe remains.
    cleanup = np.zeros(board.shape[:2], dtype=np.uint8)
    cv2.polylines(cleanup, lines, False, 255, thickness=13)
    for dot in GRID_DOTS:
        cv2.circle(cleanup, dot, 8, 255, thickness=cv2.FILLED)
    texture = cv2.inpaint(board, cleanup, 6, cv2.INPAINT_TELEA)

    scale = 4
    ink = np.zeros((BOARD_SIZE * scale, BOARD_SIZE * scale), dtype=np.uint8)
    cv2.polylines(ink, [line * scale for line in lines], False, 215, thickness=8)
    for x, y in GRID_DOTS:
        cv2.circle(ink, (x * scale, y * scale), 4 * scale, 235, thickness=cv2.FILLED)
    coverage = cv2.resize(ink, (BOARD_SIZE, BOARD_SIZE), interpolation=cv2.INTER_AREA)
    alpha = coverage[:, :, None].astype(np.float32) / 255
    restored = texture * (1 - alpha) + np.float32((67, 38, 23)) * alpha

    # Keep the engraved border and fade the new strokes into their original endpoints.
    distance = np.arange(BOARD_SIZE, dtype=np.float32)
    fade_x = np.clip(np.minimum(distance - 35, 894 - distance) / 12, 0, 1)
    fade_y = np.clip(np.minimum(distance - 32, 884 - distance) / 12, 0, 1)
    fade = np.minimum(fade_y[:, None], fade_x[None, :])[:, :, None]
    return np.rint(board * (1 - fade) + restored * fade).astype(np.uint8)


def grid_intersection(column: int, row: int) -> tuple[int, int]:
    column_x = [xs[column] for xs in GRID_COLUMNS]
    row_y = [ys[row] for ys in GRID_ROWS]
    x = column_x[1]
    # The drawn lines are slightly sloped. Interpolate both until they agree
    # at display-pixel precision.
    for _ in range(3):
        y = np.interp(x, GRID_ROW_X, row_y)
        x = np.interp(y, GRID_COLUMN_Y, column_x)
    return round(x), round(y)


def load_board(assets_dir: Path) -> pygame.Surface:
    reference = pygame.image.load(assets_dir / "ht_game2.png")
    source = pygame.surfarray.array3d(reference).transpose(1, 0, 2).copy()
    edge = BOARD_RENDER_SIZE - 1
    square = ((0, 0), (edge, 0), (edge, edge), (0, edge))
    transform = cv2.getPerspectiveTransform(np.float32(BOARD_CORNERS), np.float32(square))
    render_size = (BOARD_RENDER_SIZE, BOARD_RENDER_SIZE)
    board = cv2.warpPerspective(source, transform, render_size, flags=cv2.INTER_LANCZOS4)
    softened = cv2.GaussianBlur(board, (0, 0), 3.2)
    board = cv2.addWeighted(board, 2.15, softened, -1.15, 0)
    board = cv2.resize(board, (BOARD_SIZE, BOARD_SIZE), interpolation=cv2.INTER_AREA)
    board = restore_board_grid(board)
    return pygame.image.frombytes(board.tobytes(), (BOARD_SIZE, BOARD_SIZE), "RGB").convert()


def make_stone(table: pygame.Surface, crop: tuple[int, int, int]) -> pygame.Surface:
    x, y, radius = crop
    sample = table.subsurface((x - radius, y - radius, 2 * radius + 1, 2 * radius + 1))
    diameter = STONE_RADIUS * 2 + 1
    sample = pygame.transform.smoothscale(sample, (diameter, diameter)).convert_alpha()
    offset = np.arange(diameter) - STONE_RADIUS
    distance = np.hypot(offset[:, None], offset[None, :])
    pygame.surfarray.pixels_alpha(sample)[:] = np.rint(
        np.clip(STONE_RADIUS + 0.5 - distance, 0, 1) * 255
    ).astype(np.uint8)

    # A soft contact shadow makes the cutout sit on the wooden surface.
    padding = 8
    coordinates = np.arange(diameter + 2 * padding) - STONE_RADIUS - padding
    shadow_distance = np.hypot(coordinates[:, None] + 1, coordinates[None, :] - 3)
    sprite = pygame.Surface((len(coordinates), len(coordinates)), pygame.SRCALPHA)
    sprite.fill((29, 12, 4))
    pygame.surfarray.pixels_alpha(sprite)[:] = np.rint(
        np.clip((STONE_RADIUS + 3 - shadow_distance) / 6, 0, 1) * 145
    ).astype(np.uint8)
    sprite.blit(sample, (padding, padding))
    return sprite


def make_counter_panel() -> pygame.Surface:
    width, height = 246, 154
    panel = pygame.Surface((width, height + 8), pygame.SRCALPHA)
    frame = pygame.Rect(0, 0, width, height)
    pygame.draw.rect(panel, (23, 11, 5, 165), frame.move(0, 6), border_radius=18)
    pygame.draw.rect(panel, (43, 23, 14, 246), frame, border_radius=18)
    pygame.draw.rect(panel, (194, 135, 77), frame, width=2, border_radius=18)
    pygame.draw.rect(panel, (106, 66, 38), frame.inflate(-10, -10), width=1, border_radius=13)
    pygame.draw.line(panel, (129, 85, 48), (37, 66), (width - 38, 66))
    return panel


def make_board_stone_shadow() -> pygame.Surface:
    padding = 16
    size = 2 * (STONE_RADIUS + padding) + 1
    center = size // 2
    opacity = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(opacity, (center, center), (STONE_RADIUS, STONE_RADIUS - 3), 0, 0, 360, 145, -1)
    opacity = cv2.GaussianBlur(opacity, (0, 0), 4.5)

    shadow = pygame.Surface((size, size), pygame.SRCALPHA)
    shadow.fill((25, 12, 6))
    pygame.surfarray.pixels_alpha(shadow)[:] = opacity.T
    return shadow


class MainScreen:
    def __init__(self, assets_dir: Path, stone_count: int) -> None:
        self.board = load_board(assets_dir)
        table = pygame.image.load(assets_dir / "alkkagi-game-table.png").convert()
        self.background = pygame.transform.smoothscale(table, SCREEN_SIZE)
        center = (SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2)
        self.board_rect = self.board.get_rect(center=center)

        center_column = len(GRID_COLUMNS[1]) // 2
        center_row = len(GRID_ROWS[1]) // 2
        self.stones: dict[str, list[tuple[int, int]]] = {"백돌": [], "흑돌": []}
        for offset, stones_in_row in zip((3, 5, 6), STONE_FORMATIONS[stone_count]):
            first_column = center_column - (stones_in_row - 1)
            columns = range(first_column, first_column + stones_in_row * 2, 2)
            for side, row in (("백돌", center_row - offset), ("흑돌", center_row + offset)):
                for column in columns:
                    x, y = grid_intersection(column, row)
                    self.stones[side].append((self.board_rect.left + x, self.board_rect.top + y))
        self.stone_images = {side: make_stone(table, crop) for side, crop in STONE_CROPS.items()}
        self.stone_shadow = make_board_stone_shadow()
        self.counter_panel = make_counter_panel()
        font = pygame.font.SysFont("malgungothic,notosanscjkkr,applegothic", 34, bold=True)
        self.labels = {side: font.render(side, True, (249, 229, 199)) for side in self.stones}
        self.count_font = pygame.font.Font(None, 80)

        self.shadow = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
        shadow_rect = self.board_rect.move(0, 13)
        for spread, opacity in ((36, 12), (24, 25), (12, 55), (0, 110)):
            pygame.draw.rect(
                self.shadow,
                (0, 0, 0, opacity),
                shadow_rect.inflate(spread, spread),
                border_radius=18 + spread // 2,
            )

    def draw(self, screen: pygame.Surface) -> None:
        screen.blit(self.background, (0, 0))
        screen.blit(self.shadow, (0, 0))
        screen.blit(self.board, self.board_rect)

        # The table light comes from the upper right.
        shadow_rect = self.stone_shadow.get_rect()
        for positions in self.stones.values():
            for x, y in positions:
                shadow_rect.center = (x - 7, y + 9)
                screen.blit(self.stone_shadow, shadow_rect)

        for side, positions in self.stones.items():
            stone = self.stone_images[side]
            for position in positions:
                screen.blit(stone, stone.get_rect(center=position))

        for side, x in zip(self.stones, (247, 1673)):
            panel = self.counter_panel.get_rect(midtop=(x, 619))
            screen.blit(self.counter_panel, panel)
            label = self.labels[side]
            screen.blit(label, label.get_rect(center=(x, panel.top + 34)))
            stone = self.stone_images[side]
            count = self.count_font.render(str(len(self.stones[side])), True, (255, 242, 217))
            row_width = stone.get_width() + 8 + count.get_width()
            stone_rect = stone.get_rect(midleft=(x - row_width // 2, panel.top + 108))
            screen.blit(stone, stone_rect)
            screen.blit(count, count.get_rect(midleft=(stone_rect.right + 8, stone_rect.centery)))
