import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pygame

from hand_render import FINGERS, PoseCleaner, fixed_size_pose, render_cartoon_hand
from impact_effect import PowerImpact
from hand_tracking import (
    FLICK_FINGERS, HAND_CONNECTIONS, INDEX_CHAIN, INDEX_TIP, SLAP_DISTANCE, THUMB_TIP, WRIST, Flick, Hand,
    HandTracker, is_pointing,
)
from cpu import DEFAULT_DIFFICULTY, CpuPlanner, Shot, simulate
from network import NetworkMatch
from replay import REPLAY_LABEL_SIZE, REPLAY_TURN_PAUSE, Replay, ShotRecording
from result_screen import DEFEAT, DRAW, VICTORY, ResultScreen
from stone_audio import play_stone_sound
from stones import FALL_TIME, FOLLOW_THROUGH_M, Collision, Hit, Stone, StoneBoard
from webcam import DEFAULT_CAMERA_RESOLUTION, Webcam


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



# Webcam panel (right of the board) and the hand-tracking status under it.
WEBCAM_PANEL_WIDTH = 440
WEBCAM_PLACEHOLDER_HEIGHT = 248  # same as a 16:9 camera image, so the status panel doesn't move
WEBCAM_RADIUS = 14
WEBCAM_BORDER_COLOR = (205, 168, 121)
WEBCAM_EMPTY_COLOR = (28, 19, 14)
WEBCAM_TEXT_COLOR = (205, 168, 121)
STATUS_PANEL_HEIGHT = 262
KOREAN_FONTS = "malgungothic,notosanscjkkr,applegothic"

HAND_COLOR = (110, 200, 255)  # skeleton, flick arrow and status text
HAND_SLEEVE_COLOR = (66, 132, 214)
# Each side's hand colors (skeleton/arrow/text, sleeve): black plays a blue arm, white an orange one.
SIDE_HAND_COLORS = {
    "흑돌": (HAND_COLOR, HAND_SLEEVE_COLOR),
    "백돌": ((255, 168, 92), (226, 106, 46)),
}
# On-board hand size, from the real-world ratio of a go stone to an adult woman's hand,
# fixed whatever the camera distance.
STONE_DIAMETER_PX = STONE_RADIUS * 2 + 1  # stone sprite diameter on the board
STONE_DIAMETER_MM = 22.2  # standard go stone
PALM_LENGTH_MM = 95  # average adult female hand, wrist to middle-finger knuckle
HAND_SIZE = round(STONE_DIAMETER_PX * PALM_LENGTH_MM / STONE_DIAMETER_MM)  # wrist to middle knuckle, px
# Reaching the board edges without the hand leaving the camera view.
CAMERA_MARGIN = 0.15  # fraction of the camera square kept free on each side so the whole hand stays visible
EDGE_WARNING = 0.02  # warn when a landmark is this close (fraction of the frame) to the camera image edge
ANCHOR_KNUCKLES = (5, 9)  # index and middle knuckles: the point of the hand that follows the camera
HAND_REACH = 0.35  # knuckles to the hitting fingertip in a flick pose, in hand sizes; the knuckles may go
                   # this far past the board so the fingertip still reaches stones at the edge
CHARGED_COLOR = (255, 80, 80)
IGNORED_HAND_COLOR = (150, 150, 150)  # hands other than the active one, webcam panel only
FLICK_EFFECT_TIME = 1.0  # seconds a flick arrow stays on screen
POWER_IMPACT_MIN_POWER = 0.8  # flicks at least this strong (0-1) that knock an opponent off get the burst
POWER_SOUND_MIN_POWER = 0.8
# Speed trail: a flick at SPEED_TRAIL_MIN_POWER or more flashes where the fingertip struck and leaves a
# trail behind the struck stone for SPEED_TRAIL_TIME.
SPEED_TRAIL_TIME = 0.75
SPEED_TRAIL_MIN_POWER = 0.80
SPEED_TRAIL_SIZE = 242  # maximum trail width in logical pixels
SPEED_FLASH_TIME = 0.22
FLICK_ARROW_MIN = 80  # arrow length in board pixels at zero power
FLICK_ARROW_MAX = 380  # arrow length in board pixels at full power

HAND_OPACITY = 0.72  # the hand is drawn see-through so stones under it stay visible

# Single-player match: the player flicks black, the computer answers with white.
SINGLE_PLAYER_MODE = "1인 대전"
PLAYER_SIDE = "흑돌"
CPU_SIDE = "백돌"
# Local two-player match: black and white take turns at the same camera, black first. Each
# player's board orientation (slap turns) is remembered and restored when their turn comes.
TWO_PLAYER_MODE = "2인 대전"
# Network match: each player flicks their own color on their own PC, the host black. The player
# whose turn it is sends the shot (struck stone and its velocity); once the stones stop, that same
# player sends where every stone ended up, and the other board takes those positions so the two
# never drift apart. Positions go over the network as on the upright board, whatever each player's view.
NETWORK_MODE = "2인 대전(네트워크)"
TUTORIAL_MODE = "튜토리얼"
TUTORIAL_TARGET_GRID = ((3, 6), (6, 4), (9, 5))
TUTORIAL_STRIKER_GRID = (6, 10)
TUTORIAL_INSTRUCTIONS = {
    "aim": ("순서대로 하나씩 쳐 보세요!", ("아래쪽 흑돌의 방향을 바꿔 가며", "백돌을 번호 순서대로 맞히세요.")),
    "retry": ("다시 쳐 보세요!", ("흑돌로 표시된 백돌을", "한 번에 하나만 맞히세요.")),
    "rotate": ("손바닥으로 판을 돌려 보세요!", ("오른손 손바닥을 카메라에 보인 뒤,", "왼쪽으로 쓸어 넘기세요.", "판이 반시계 방향으로 돌아갑니다.")),
    "done": ("튜토리얼 완료!", ("R: 다시 연습하기", "ESC: 메뉴로 돌아가기")),
}
SETTLE_GRACE = 2.0  # seconds the receiving board may keep sliding before it takes the sender's positions
TURN_PAUSE = 0.5  # seconds after every stone stopped before the next turn starts
CPU_THINK_TIME = 1.0  # minimum seconds the computer "thinks" before aiming
CPU_AIM_TIME = 0.8  # seconds the computer's aim line shows before it flicks
CPU_AIM_COLOR = (255, 214, 120)
TURN_TEXT_COLOR = (249, 229, 199)
ACTIVE_PANEL_COLOR = (255, 214, 120)

# Beginner mode: while the player holds a flick pose, a guide shows which stone the flick would hit
# and which way that stone would go. Turned on and off with the button at the lower left: pointing
# (only the index finger out) moves a pointer over the whole screen, and resting it on the button
# for SELECT_TIME presses it.
GUIDE_MIN_SNAP = 0.25  # hand sizes the fingertip still has to travel to straighten; less shows no guide
GUIDE_LENGTH = 300  # px of the dashed line showing where the hit stone goes
GUIDE_MISS_COLOR = (200, 200, 200)
GUIDE_OUTLINE_SHADE = 0.3  # guide lines get a rim this dark a shade of their color, to stand out on the wood
GUIDE_OUTLINE = 3  # px of that rim on each side
# The guide is a geometric guess, so it learns from the player's real flicks: the angle between the
# guessed and the real fingertip movement is averaged in at this rate, per player and hand.
GUIDE_LEARN_RATE = 0.3
GUIDE_MAX_TURN = np.radians(60)  # the most the learned correction may turn the guide
BEGINNER_NOTE_TIME = 1.6  # seconds the "beginner mode on/off" message stays on the board
BEGINNER_BUTTON = pygame.Rect(124, 800, 246, 86)  # under the white stone counter
SELECT_TIME = 0.8  # seconds the pointer must rest on a button to press it
POINTER_GRACE = 0.15  # seconds the pointing pose may be misread before the pointer disappears
POINTER_RADIUS = 12  # px
POINTER_RING_RADIUS = 26  # px; fills up around the pointer while it rests on the button
BEGINNER_ON_COLOR = (255, 214, 120)

# Board rotation: slapping with the right hand turns the board a quarter turn to the left.
ROTATE_TIME = 0.7  # seconds the turn takes
ROTATE_LIFT = 22  # extra px the board's shadow drops halfway through, as if the board were lifted
BOARD_SHADOW_OFFSET = 13  # px the board's shadow falls below it
BOARD_LAYER_PADDING = STONE_RADIUS + 24  # room around the board for stones (and their shadows) at the edge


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


def load_speed_trail_images(assets_dir: Path) -> dict[str, tuple[pygame.Surface, pygame.Surface]]:
    """(contact flash, trail) images per stone color: dark ones for black stones, light for white."""
    flash = pygame.image.load(assets_dir / "alkkagi-power-impact.png").convert_alpha()
    trail = pygame.image.load(assets_dir / "alkkagi-speed-trail.png").convert_alpha()
    trail = pygame.transform.smoothscale_by(trail, SPEED_TRAIL_SIZE / trail.get_width())
    for image in (flash, trail):
        alpha = pygame.surfarray.pixels_alpha(image)
        alpha[:] = np.minimum(alpha * 1.25, 255).astype(np.uint8)
        del alpha

    dark_flash, dark_trail = flash.copy(), trail.copy()
    for image in (dark_flash, dark_trail):
        image.fill((30, 27, 25), special_flags=pygame.BLEND_RGB_MULT)
    return {PLAYER_SIDE: (dark_flash, dark_trail), CPU_SIDE: (flash, trail)}


def make_controls_panel(assets_dir: Path, instructions: tuple[str, tuple[str, ...]] | None = None) -> pygame.Surface:
    panel = pygame.Surface((WEBCAM_PANEL_WIDTH, 196), pygame.SRCALPHA)
    paper = pygame.Rect(0, 0, panel.get_width(), panel.get_height() - 6)
    ink = (63, 35, 22)
    pygame.draw.rect(panel, (27, 13, 6, 155), paper.move(0, 6), border_radius=16)
    pygame.draw.rect(panel, (232, 201, 159), paper, border_radius=16)
    pygame.draw.rect(panel, (185, 139, 96), paper, width=2, border_radius=16)

    heading_font = pygame.font.SysFont(KOREAN_FONTS, 26, bold=True)
    body_font = pygame.font.SysFont(KOREAN_FONTS, 24, bold=True)
    title, lines = instructions or ("조작 방법", ("카메라에 손이 보이도록 올리고,", "엄지와 검지로 알을 튕겨 보세요!"))
    heading = heading_font.render(title, True, (255, 242, 217))
    heading_rect = heading.get_rect(midleft=(29, 35))
    pygame.draw.rect(panel, ink, heading_rect.inflate(24, 10), border_radius=15)
    panel.blit(heading, heading_rect)
    for index, line in enumerate(lines):
        panel.blit(body_font.render(line, True, ink), (23, (82 if instructions else 114) + 34 * index))

    if instructions is not None:
        return panel

    drawing = pygame.image.load(assets_dir / "alkkagi-controls-gesture.png").convert_alpha()
    drawing = drawing.subsurface(drawing.get_bounding_rect(min_alpha=32))
    drawing = pygame.transform.smoothscale_by(drawing, 102 / drawing.get_height())
    panel.blit(drawing, drawing.get_rect(topright=(panel.get_width() - 23, 6)))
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


def make_board_shadow() -> pygame.Surface:
    """The board's soft drop shadow, centered on the board so it can be turned with it."""
    padding = 24
    shadow = pygame.Surface((BOARD_SIZE + 2 * padding, BOARD_SIZE + 2 * padding), pygame.SRCALPHA)
    rect = pygame.Rect(padding, padding, BOARD_SIZE, BOARD_SIZE)
    for spread, opacity in ((36, 12), (24, 25), (12, 55), (0, 110)):
        pygame.draw.rect(shadow, (0, 0, 0, opacity), rect.inflate(spread, spread), border_radius=18 + spread // 2)
    return shadow


def rotation_scale(angle: float) -> float:
    """How much to shrink a square turned by `angle` (radians) so its bounding box keeps the
    unturned size: the turning board stays inside its own footprint and never covers the stone
    bowls or panels beside it."""
    return 1 / (abs(np.cos(angle)) + abs(np.sin(angle)))


def ease_in_out(t: float) -> float:
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def play_area(frame_size: tuple[int, int]) -> tuple[float, float, float]:
    """The square of the camera frame the knuckles move in: (left, top, side).

    It is the centered square inset by CAMERA_MARGIN, so the whole hand stays in view (and tracked)
    even when the knuckles are at the edge of the play area.
    """
    width, height = frame_size
    side = min(width, height)
    inset = side * CAMERA_MARGIN
    return (width - side) / 2 + inset, (height - side) / 2 + inset, side - 2 * inset


def reach_area(board: pygame.Rect) -> pygame.Rect:
    """Where the knuckles can be placed on screen: the board grown by the hand's reach on every
    side, so the fingertips can reach stones right at the board edge."""
    reach = round(HAND_REACH * HAND_SIZE)
    return board.inflate(2 * reach, 2 * reach)


def frame_to_board(points: np.ndarray, frame_size: tuple[int, int], board: pygame.Rect) -> np.ndarray:
    """Maps camera-frame positions in the play area onto the board's reach area (screen pixels)."""
    left, top, side = play_area(frame_size)
    area = reach_area(board)
    scale = np.array([area.width / side, area.height / side])
    return (points - (left, top)) * scale + area.topleft


def frame_to_screen(point: np.ndarray, frame_size: tuple[int, int]) -> np.ndarray:
    """Maps a camera-frame position in the play area onto the whole screen (for the pointer)."""
    left, top, side = play_area(frame_size)
    return np.clip((point - (left, top)) / side, 0.0, 1.0) * SCREEN_SIZE


def knuckles(points: np.ndarray) -> np.ndarray:
    """Where the hand is placed from: the index and middle knuckles. They stay still while a
    finger or the thumb flicks, and sit right next to the point that hits the stone."""
    return points[list(ANCHOR_KNUCKLES)].mean(axis=0)


def near_frame_edge(hand: Hand) -> bool:
    """True when part of the hand touches the camera image edge, where tracking gets lost."""
    margin = min(hand.frame_size) * EDGE_WARNING
    return bool(
        (hand.points < margin).any() or (hand.points > np.array(hand.frame_size) - margin).any()
    )


def hand_on_board(hand: Hand, board: pygame.Rect) -> np.ndarray:
    """The hand's landmarks on screen: placed where the knuckles are, drawn at a fixed size."""
    pose = fixed_size_pose(hand, HAND_SIZE)
    return frame_to_board(knuckles(hand.points), hand.frame_size, board) + pose - knuckles(pose)


def draw_hand(
    screen: pygame.Surface, points: np.ndarray, color: tuple[int, int, int], charged: bool, width: int
) -> None:
    for start, end in HAND_CONNECTIONS:
        pygame.draw.line(screen, color, points[start], points[end], width)
    for point in points:
        pygame.draw.circle(screen, color, point, width + 1)
    tip_color = CHARGED_COLOR if charged else (255, 255, 255)
    for tip in (THUMB_TIP, *FLICK_FINGERS.values()):
        pygame.draw.circle(screen, tip_color, points[tip], width * 2 + 2)


def draw_dashed(
    screen: pygame.Surface, start: np.ndarray, end: np.ndarray, color: tuple[int, ...], width: int, dash: int = 14
) -> None:
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1:
        return
    unit = direction / length
    for offset in np.arange(0, length, dash * 2):
        pygame.draw.line(screen, color, start + unit * offset, start + unit * min(offset + dash, length), width)


def draw_arrow(
    screen: pygame.Surface, start: np.ndarray, end: np.ndarray, color: tuple[int, ...], width: int,
    dashed: bool = False, outline: int = 0,
) -> None:
    """outline > 0 rims the arrow with that many px of a darker shade of its color, so light colors
    stay visible on the wooden board."""
    rim = shade(color)
    for line_color, line_width in ([(rim, width + outline * 2)] if outline else []) + [(color, width)]:
        if dashed:
            draw_dashed(screen, start, end, line_color, line_width)
        else:
            pygame.draw.line(screen, line_color, start, end, line_width)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1:
        return
    unit = direction / length
    normal = np.array([-unit[1], unit[0]])
    head = width * 4
    tip = [end, end - unit * head + normal * head * 0.6, end - unit * head - normal * head * 0.6]
    pygame.draw.polygon(screen, color, tip)
    if outline:
        pygame.draw.polygon(screen, rim, tip, outline)


def shade(color: tuple[int, ...]) -> tuple[int, ...]:
    """A darker version of color (alpha kept), for rims that set it off from the board."""
    return (*(int(v * GUIDE_OUTLINE_SHADE) for v in color[:3]), *color[3:])


def rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def snap_motion(points: np.ndarray) -> np.ndarray | None:
    """Where the index fingertip goes when the curled finger snaps straight (screen pixels): a
    stretched finger lines up with the back of the hand (wrist to index knuckle) and reaches as far as
    the finger is long. None when the finger is already (nearly) straight."""
    knuckle = points[INDEX_CHAIN[0]]
    along = knuckle - points[WRIST]
    if float(np.linalg.norm(along)) < 1e-6:
        return None
    length = sum(float(np.linalg.norm(points[b] - points[a])) for a, b in zip(INDEX_CHAIN, INDEX_CHAIN[1:]))
    motion = knuckle + along / float(np.linalg.norm(along)) * length - points[INDEX_TIP]
    if float(np.linalg.norm(motion)) < GUIDE_MIN_SNAP * HAND_SIZE:
        return None
    return motion


class WebcamPanel:
    def __init__(self, center_x: int, top: int, webcam: Webcam, tracker: HandTracker) -> None:
        self.center_x = center_x
        self.top = top
        self.webcam = webcam
        self.tracker = tracker
        self.font = pygame.font.Font(None, 34)
        self._source: np.ndarray | None = None
        self._image: pygame.Surface | None = None

    def _rect(self, height: int) -> pygame.Rect:
        rect = pygame.Rect(0, self.top, WEBCAM_PANEL_WIDTH, height)
        rect.centerx = self.center_x
        return rect

    def _frame_image(self, frame: np.ndarray) -> pygame.Surface:
        if frame is self._source and self._image is not None:
            return self._image
        height, width = frame.shape[:2]
        scale = WEBCAM_PANEL_WIDTH / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        image = pygame.Surface(size, pygame.SRCALPHA)
        image.blit(pygame.image.frombuffer(rgb.tobytes(), size, "RGB"), (0, 0))
        # Clip the camera image to the panel's rounded corners.
        corners = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.rect(corners, (255, 255, 255, 255), corners.get_rect(), border_radius=WEBCAM_RADIUS)
        image.blit(corners, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        self._source, self._image = frame, image
        return image

    def _draw_overlay(
        self, screen: pygame.Surface, rect: pygame.Rect, frame_size: tuple[int, int], color: tuple[int, int, int]
    ) -> None:
        scale = rect.width / frame_size[0]
        # Outline where the knuckles move to cover the whole board.
        left, top, side = play_area(frame_size)
        area = pygame.Rect(rect.left + left * scale, rect.top + top * scale, side * scale, side * scale)
        pygame.draw.rect(screen, (255, 255, 255), area, width=1)
        for hand in self.tracker.ignored_hands():
            draw_hand(screen, hand.points * scale + rect.topleft, IGNORED_HAND_COLOR, False, 1)
        for hand in self.tracker.hands():
            pygame.draw.circle(screen, (255, 255, 255), knuckles(hand.points) * scale + rect.topleft, 4)
            draw_hand(screen, hand.points * scale + rect.topleft, color, self.tracker.is_charged(), 1)

    def draw(self, screen: pygame.Surface, color: tuple[int, int, int] = HAND_COLOR) -> int:
        """Draws the panel and returns its bottom edge."""
        frame = self.webcam.latest_frame()
        if frame is None:
            rect = self._rect(WEBCAM_PLACEHOLDER_HEIGHT)
            pygame.draw.rect(screen, WEBCAM_EMPTY_COLOR, rect, border_radius=WEBCAM_RADIUS)
            message = "Webcam not found" if self.webcam.failed else "Connecting to webcam..."
            text = self.font.render(message, True, WEBCAM_TEXT_COLOR)
            screen.blit(text, text.get_rect(center=rect.center))
        else:
            image = self._frame_image(frame)
            rect = image.get_rect(top=self.top, centerx=self.center_x)
            screen.blit(image, rect)
            self._draw_overlay(screen, rect, (frame.shape[1], frame.shape[0]), color)
        pygame.draw.rect(screen, WEBCAM_BORDER_COLOR, rect, width=3, border_radius=WEBCAM_RADIUS)
        return rect.bottom


@dataclass
class SpeedTrail:
    started_at: float
    stone: Stone
    contact: pygame.Vector2  # where the fingertip struck (board pixels)
    direction: pygame.Vector2


class MainScreen:
    def __init__(
        self, assets_dir: Path, stone_count: int, mode: str = SINGLE_PLAYER_MODE, difficulty: str | None = None,
        beginner: bool = False, network: NetworkMatch | None = None,
        *, camera_size: tuple[int, int] = DEFAULT_CAMERA_RESOLUTION,
    ) -> None:
        self.mode = mode
        self.network = network
        self.my_side = network.side if network is not None else PLAYER_SIDE  # the color flicked at this PC
        self.pending_settle: tuple[float, list] | None = None  # (when it came, the shooter's final stones)
        self.network_note: str | None = None  # why the network match stopped
        self.beginner = beginner  # show where the flick will send the stone
        self.beginner_note: float | None = None  # when beginner mode was last switched
        # Learned guide correction (radians) per (side, hand), from the player's real flicks.
        self.guide_turn: dict[tuple[str, str], float] = {}
        self.pointer: np.ndarray | None = None  # screen position the index finger points at
        self.pointer_seen = 0.0  # last frame the pointing pose was seen
        self.pointed: str | None = None  # the button the pointer rests on (see _buttons)
        self.select_since: float | None = None  # when the pointer came to rest on that button
        self.select_done = False  # the button was pressed; the pointer has to leave it to press again
        self.wants_menu = False  # the menu button was pressed; main goes back to the title screen
        self.difficulty = difficulty or DEFAULT_DIFFICULTY
        self.single_player = mode == SINGLE_PLAYER_MODE
        self.two_player = mode == TWO_PLAYER_MODE
        self.tutorial = mode == TUTORIAL_MODE
        self.turn_based = self.single_player or self.two_player or network is not None
        self.upright_board = load_board(assets_dir)
        self.board = self.upright_board
        table = pygame.image.load(assets_dir / "alkkagi-game-table.png").convert()
        self.background = pygame.transform.smoothscale(table, SCREEN_SIZE)
        center = (SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2)
        self.board_rect = self.board.get_rect(center=center)

        self.stone_count = stone_count
        self.stone_images = {side: make_stone(table, crop) for side, crop in STONE_CROPS.items()}
        self.stone_shadow = make_board_stone_shadow()
        self.stones = StoneBoard((BOARD_SIZE, BOARD_SIZE), STONE_DIAMETER_PX)
        self.speed_trail_images = load_speed_trail_images(assets_dir)
        self.result: ResultScreen | None = None  # the victory/defeat screen once a match is over
        self.reset_stones()
        self.counter_panel = make_counter_panel()
        font = pygame.font.SysFont(KOREAN_FONTS, 34, bold=True)
        self.labels = {side: font.render(side, True, (249, 229, 199)) for side in STONE_CROPS}
        self.turn_font = pygame.font.SysFont(KOREAN_FONTS, 40, bold=True)
        self.badge_font = pygame.font.SysFont(KOREAN_FONTS, 26, bold=True)
        self.hint_font = pygame.font.SysFont(KOREAN_FONTS, 17, bold=True)
        self.note_font = pygame.font.SysFont(KOREAN_FONTS, 52, bold=True)
        self.count_font = pygame.font.Font(None, 80)
        self.replay_font = pygame.font.Font(None, REPLAY_LABEL_SIZE)

        self.shadow = make_board_shadow()

        self.webcam = Webcam(size=camera_size)
        self.tracker = HandTracker(self.webcam, assets_dir / "models" / "hand_landmarker.task")
        self.status_font = pygame.font.Font(None, 28)
        # (start time, power, fingertip path, hit, arrow color): player flicks and computer shots alike.
        self.flick_effects: list[tuple[float, float, list[np.ndarray], Hit | None, tuple[int, int, int]]] = []
        self.pose_cleaner = PoseCleaner()
        self.hand_seen = 0.0
        self.last_hit: tuple[Flick, Hit | None] | None = None
        self.hand_image: tuple | None = None  # (hand, charged, rendered image) of the last frame
        self.last_time = time.perf_counter()

        # Center the webcam panel in the space to the right of the board.
        panel_center_x = (self.board_rect.right + SCREEN_SIZE[0]) // 2
        self.webcam_panel = WebcamPanel(panel_center_x, self.board_rect.top, self.webcam, self.tracker)
        self.tutorial_panels = {
            stage: make_controls_panel(assets_dir, instructions)
            for stage, instructions in TUTORIAL_INSTRUCTIONS.items()
        } if self.tutorial else {}
        self.controls_panel = self.tutorial_panels["aim"] if self.tutorial else make_controls_panel(assets_dir)
        self.controls_rect = self.controls_panel.get_rect(midbottom=(panel_center_x, self.board_rect.bottom))

    def reset_stones(self) -> None:
        """Places the starting formation for the chosen number of stones (board pixels) and gives
        the first turn to the player."""
        # Turn state. Single player: "player" -> "settle" -> "cpu_think" -> "cpu_aim" -> "settle" ->
        # "player" ...; two players: "player" (black) -> "settle" -> "player" (white) -> "settle" ...;
        # network: "player" -> "settle" on this PC's turns, "remote" on the other player's.
        # Either way until one side has no stones left ("over").
        self.turn = PLAYER_SIDE
        self.phase = "player" if self.turn == self.my_side else "remote"
        self.pending_settle = None
        self.phase_start = time.perf_counter()
        self.planner: CpuPlanner | None = None
        self.cpu_shot: Shot | None = None
        self.winner: str | None = None
        if self.result is not None:
            self.result.close()
            self.result = None
        self.board = self.upright_board  # a new game starts with the board turned back upright
        self.rotation_start: float | None = None  # when the board started turning, while it turns
        self.quarter_turns = 0  # how far the shown board is turned left from upright (0-3)
        # Each side's own turn, restored on its turn. White sits across the board, so it starts
        # turned half way round with its own stones nearest.
        self.side_views = {PLAYER_SIDE: 0, CPU_SIDE: 2}
        self.slap_note: tuple[float, str] | None = None  # (time, message) about the last slap
        self.stones.clear()
        self.power_impacts: list[PowerImpact] = []
        self.speed_trails: list[SpeedTrail] = []
        self.power_shot = False  # a power shot is under way and its first collision gets the burst
        self.recording: ShotRecording | None = None  # the shot under way, frame by frame
        self.replay: Replay | None = None  # the slow-motion replay being shown
        if self.tutorial:
            self.tutorial_next = 0
            self.tutorial_stage = "aim"
            self.tutorial_contacts: set[int] | None = None
            self._place_tutorial_stones()
            return
        center_column = len(GRID_COLUMNS[1]) // 2
        center_row = len(GRID_ROWS[1]) // 2
        for offset, stones_in_row in zip((3, 5, 6), STONE_FORMATIONS[self.stone_count]):
            first_column = center_column - (stones_in_row - 1)
            columns = range(first_column, first_column + stones_in_row * 2, 2)
            for side, row in (("백돌", center_row - offset), ("흑돌", center_row + offset)):
                for column in columns:
                    self.stones.add_stone(side, grid_intersection(column, row))
        if self.network is not None:
            self._show_view(self.my_side)  # white sits across the board

    def _place_tutorial_stones(self) -> None:
        self.stones.clear()
        self.speed_trails.clear()
        self.tutorial_targets = {
            index: self.stones.add_stone(CPU_SIDE, grid_intersection(column, row), number=index)
            for index, (column, row) in enumerate(TUTORIAL_TARGET_GRID) if index >= self.tutorial_next
        }
        self.stones.add_stone(PLAYER_SIDE, grid_intersection(*TUTORIAL_STRIKER_GRID), number=len(TUTORIAL_TARGET_GRID))

    def _update_tutorial_shot(self, collisions: list[Collision]) -> None:
        if self.tutorial_contacts is None:
            return
        for collision in collisions:
            self.tutorial_contacts.update(collision.body_ids)
        if not self.stones.settled:
            return
        hit_targets = {index for index, stone in self.tutorial_targets.items()
                       if id(stone.body) in self.tutorial_contacts}
        if hit_targets == {self.tutorial_next}:
            self.tutorial_next += 1
            self.tutorial_stage = "aim" if self.tutorial_next < len(TUTORIAL_TARGET_GRID) else "rotate"
        else:
            self.tutorial_stage = "retry"
        self.tutorial_contacts = None
        self.flick_effects.clear()
        self._place_tutorial_stones()

    def _draw_tutorial_targets(self, screen: pygame.Surface) -> None:
        for index, stone in self.tutorial_targets.items():
            if not stone.on_board:
                continue
            center = self.board_rect.topleft + pygame.Vector2(*stone.position)
            if index == self.tutorial_next:
                pygame.draw.circle(screen, (255, 197, 84), center, STONE_RADIUS + 5, width=3)
            label = self.badge_font.render(str(index + 1), True, (63, 35, 22))
            screen.blit(label, label.get_rect(center=center))

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.tutorial and event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            self._restart()
            self.flick_effects.clear()
            self.last_hit = None
            self.tracker.pop_flicks()
            self.tracker.pop_slaps()

    def _restart(self) -> None:
        if self.network is None:
            self.reset_stones()
        elif self.phase == "over" and self.network_note is None:
            # Mid-match the two boards would part ways, so a network rematch waits for the end.
            self.network.client.send({"type": "restart"})
            self.reset_stones()

    def _toggle_beginner(self, now: float) -> None:
        self.beginner = not self.beginner
        self.beginner_note = now

    # --- flicks -> physics ----------------------------------------------------------------------

    def _flick_path(self, flick: Flick) -> list[np.ndarray]:
        """Where the drawn fingertip went during the flick (board pixels): from its held position
        (averaged over the last few held frames) through every tracked frame of the release, plus a
        little follow-through past the last one."""
        def tip_at(hand) -> np.ndarray:
            points = hand_on_board(self.pose_cleaner.clean(hand), self.board_rect)
            return points[flick.tip] - self.board_rect.topleft

        held = flick.held_hands or [flick.held_hand]
        path = [np.mean([tip_at(h) for h in held], axis=0)]
        path += [tip_at(h) for h in flick.release_hands]
        step = path[-1] - path[0]
        if float(np.linalg.norm(step)) > 1e-6:
            follow = FOLLOW_THROUGH_M * self.stones.px_per_m
            path.append(path[-1] + step / float(np.linalg.norm(step)) * follow)
        return path

    def _tip_radius(self, finger: str) -> float:
        """Radius of the drawn fingertip in board pixels."""
        return FINGERS[finger][1][-1] * HAND_SIZE

    def _apply_flicks(self, flicks: list[Flick], now: float) -> None:
        if self.replay is not None:
            return  # the stones on screen are the replay's, not the real ones
        if self.turn_based and self.phase != "player":
            return  # not the player's turn: the hand is still drawn but can't hit anything
        if self.tutorial and (self.tutorial_contacts is not None or self.tutorial_stage in ("rotate", "done")):
            return
        for flick in flicks:
            path = self._flick_path(flick)
            self._learn_guide(flick, path)
            colors = (self.turn,) if self.turn_based or self.tutorial else None
            hit = self.stones.flick(path, self._tip_radius(flick.finger), flick.power, flick.finger, colors)
            self.last_hit = (flick, hit)
            self.flick_effects.append((flick.timestamp, flick.power, path, hit, self._hand_colors()[0]))
            if hit is not None:
                self._play_launch(hit, flick.power)
            self._check_power_impact(hit, flick.power)
            if hit is not None and not self.tutorial:
                self._start_recording(now, hit.stone.color)
            if hit is not None and flick.power >= SPEED_TRAIL_MIN_POWER:
                self._start_speed_trail(hit, now)
            if self.network is not None and hit is not None:
                self._send_shot(hit, flick.power)
            if self.tutorial:
                if hit is None:
                    self.tutorial_stage = "retry"
                else:
                    self.tutorial_contacts = set()
                    break
            if self.turn_based and hit is not None:
                # A miss doesn't use up the turn; a hit ends it once the stones stop.
                self._set_phase("settle")
                break

    # --- beginner guide -------------------------------------------------------------------------

    def _learn_guide(self, flick: Flick, path: list[np.ndarray]) -> None:
        """Compares where the guide would have pointed with where the fingertip really went, and
        nudges this player's correction toward it."""
        if flick.finger != "index" or len(path) < 2:
            return
        held = flick.held_hands or [flick.held_hand]
        guesses = [snap_motion(hand_on_board(self.pose_cleaner.clean(h), self.board_rect)) for h in held]
        guesses = [g for g in guesses if g is not None]
        actual = path[-1] - path[0]
        if not guesses or float(np.linalg.norm(actual)) < 1e-6:
            return
        guess = np.mean(guesses, axis=0)
        error = float(np.arctan2(guess[0] * actual[1] - guess[1] * actual[0], guess @ actual))
        key = (self.turn, flick.handedness)
        turn = self.guide_turn.get(key, 0.0)
        turn += GUIDE_LEARN_RATE * (error - turn)
        self.guide_turn[key] = float(np.clip(turn, -GUIDE_MAX_TURN, GUIDE_MAX_TURN))

    def _draw_guide(self, screen: pygame.Surface, hand: Hand | None, points: np.ndarray | None) -> None:
        """While the flick pose is held: the fingertip's path, the stone it would hit, and the way
        that stone would go."""
        if not self.beginner or hand is None or self.rotation_start is not None:
            return
        if self.turn_based and self.phase != "player":
            return
        if not hand.touching(INDEX_TIP, already_held=True):
            return  # not in a flick pose
        motion = snap_motion(points)
        if motion is None:
            return
        motion = rotate(motion, self.guide_turn.get((self.turn, hand.handedness), 0.0))
        distance = float(np.linalg.norm(motion))
        follow = FOLLOW_THROUGH_M * self.stones.px_per_m
        origin = points[INDEX_TIP] - self.board_rect.topleft
        end = origin + motion * (distance + follow) / distance
        colors = (self.turn,) if self.turn_based or self.tutorial else None
        aim = self.stones.aim([origin, end], self._tip_radius("index"), colors)

        corner = np.array(self.board_rect.topleft)
        screen.set_clip(self.board_rect)
        if aim is None:
            draw_arrow(screen, origin + corner, end + corner, GUIDE_MISS_COLOR, 3, dashed=True, outline=GUIDE_OUTLINE)
        else:
            color = self._hand_colors()[0]
            stone, contact, push, _ = aim
            center = stone.position + corner
            draw_dashed(screen, origin + corner, contact + corner, shade(GUIDE_MISS_COLOR), 3 + GUIDE_OUTLINE * 2, dash=8)
            draw_dashed(screen, origin + corner, contact + corner, GUIDE_MISS_COLOR, 3, dash=8)
            pygame.draw.circle(screen, shade(color), center, STONE_RADIUS + 5 + GUIDE_OUTLINE, 3 + GUIDE_OUTLINE * 2)
            pygame.draw.circle(screen, color, center, STONE_RADIUS + 5, 3)
            start = center + push * (STONE_RADIUS + 8)
            draw_arrow(screen, start, start + push * GUIDE_LENGTH, color, 5, dashed=True, outline=GUIDE_OUTLINE)
        screen.set_clip(None)

    def _update_pointer(self, hand: Hand | None, now: float) -> None:
        """Moves the pointer with the pointing index finger, and presses the button it points at
        once the pointer has rested on it for SELECT_TIME."""
        if hand is not None and is_pointing(hand):
            self.pointer = frame_to_screen(hand.points[INDEX_TIP], hand.frame_size)
            self.pointer_seen = now
        elif now - self.pointer_seen > POINTER_GRACE:
            self.pointer = None
        pointed = None
        if self.pointer is not None:
            pointed = next((name for name, rect in self._buttons().items() if rect.collidepoint(self.pointer)), None)
        if pointed != self.pointed:
            self.pointed = pointed
            self.select_since, self.select_done = None, False
        if pointed is None or self.select_done:
            return
        if self.select_since is None:
            self.select_since = now
        if now - self.select_since >= SELECT_TIME:
            self.select_done = True
            self._press(pointed, now)

    def _buttons(self) -> dict[str, pygame.Rect]:
        """The buttons the pointer can press right now, by name."""
        if self.result is not None:
            return self.result.buttons() if self.result.buttons_ready else {}
        if self.network_note is not None:
            return {"menu": self._note_menu_button()}
        return {"beginner": BEGINNER_BUTTON}

    def _press(self, name: str, now: float) -> None:
        if name == "beginner":
            self._toggle_beginner(now)
        elif name == "restart":
            self._restart()
        elif name == "menu":
            self.wants_menu = True

    def _draw_pointer(self, screen: pygame.Surface, now: float) -> None:
        """The pointer, with a ring filling up while it rests on a button."""
        if self.pointer is None:
            return
        center = (round(self.pointer[0]), round(self.pointer[1]))
        if self.select_since is not None and not self.select_done:
            progress = min((now - self.select_since) / SELECT_TIME, 1.0)
            rect = pygame.Rect(0, 0, 2 * POINTER_RING_RADIUS, 2 * POINTER_RING_RADIUS)
            rect.center = center
            pygame.draw.circle(screen, (40, 22, 12), center, POINTER_RING_RADIUS, 6)
            if progress > 0:
                start = np.pi / 2
                pygame.draw.arc(screen, BEGINNER_ON_COLOR, rect, start - 2 * np.pi * progress, start, 6)
        pygame.draw.circle(screen, (40, 22, 12), center, POINTER_RADIUS + 3)
        pygame.draw.circle(screen, (255, 255, 255), center, POINTER_RADIUS)

    def _draw_beginner(self, screen: pygame.Surface) -> None:
        """The beginner mode badge under the left counter."""
        on = self.beginner
        title = self.badge_font.render(f"초보자 모드 {'ON' if on else 'OFF'}", True,
                                       BEGINNER_ON_COLOR if on else (249, 229, 199))
        hint = self.hint_font.render("검지로 가리키면 켜기/끄기", True, (205, 168, 121))
        panel = BEGINNER_BUTTON
        hovered = self.pointed == "beginner"
        backdrop = pygame.Surface(panel.size, pygame.SRCALPHA)
        fill = (88, 49, 29, 245) if hovered else (43, 23, 14, 235)
        pygame.draw.rect(backdrop, fill, backdrop.get_rect(), border_radius=16)
        screen.blit(backdrop, panel)
        border = BEGINNER_ON_COLOR if on or hovered else (129, 85, 48)
        pygame.draw.rect(screen, border, panel, width=3 if on or hovered else 2, border_radius=16)
        screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 30)))
        screen.blit(hint, hint.get_rect(center=(panel.centerx, panel.top + 63)))

    def _draw_beginner_note(self, screen: pygame.Surface, now: float) -> None:
        """A message in the middle of the board right after beginner mode is switched."""
        on = self.beginner
        if self.beginner_note is None or now - self.beginner_note > BEGINNER_NOTE_TIME:
            return
        fade = 1 - (now - self.beginner_note) / BEGINNER_NOTE_TIME
        text = self.note_font.render(f"초보자 모드 {'ON' if on else 'OFF'}", True,
                                     BEGINNER_ON_COLOR if on else (249, 229, 199))
        box = text.get_rect(center=self.board_rect.center).inflate(64, 32)
        note = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(note, (23, 11, 5, 200), note.get_rect(), border_radius=20)
        note.blit(text, text.get_rect(center=note.get_rect().center))
        note.set_alpha(round(255 * min(1.0, fade * 2)))
        screen.blit(note, box)

    # --- board rotation -------------------------------------------------------------------------

    def _request_rotation(self, now: float) -> None:
        if self.rotation_start is not None:
            return
        if self.tutorial and self.tutorial_stage != "rotate":
            return
        if self.replay is not None:
            self.slap_note = (now, "slap ignored - replay showing")
        elif self.phase != "player":
            self.slap_note = (now, "slap ignored - not your turn")
        elif not self.stones.settled:
            self.slap_note = (now, "slap ignored - stones still moving")
        else:
            self.slap_note = (now, "Slap! board turned left")
            self.rotation_start = now
            self.flick_effects = []  # their arrows point the old way

    def _update_rotation(self, now: float) -> None:
        if self.rotation_start is not None and now - self.rotation_start >= ROTATE_TIME:
            self.rotation_start = None
            self._turn_board(1)
            self.side_views[self.turn] = self.quarter_turns
            if self.tutorial:
                self.tutorial_stage = "done"

    def _turn_board(self, quarters: int) -> None:
        """Turns the board and its stones left by `quarters` quarter turns at once (no animation)."""
        quarters %= 4
        if quarters == 0:
            return
        self.board = pygame.transform.rotate(self.board, 90 * quarters)  # exact, counterclockwise
        for _ in range(quarters):
            self.stones.rotate_left()
        board_center = pygame.Vector2(BOARD_SIZE / 2, BOARD_SIZE / 2)
        angle = -90 * quarters
        for trail in self.speed_trails:
            trail.contact = board_center + (trail.contact - board_center).rotate(angle)
            trail.direction.rotate_ip(angle)
        self.quarter_turns = (self.quarter_turns + quarters) % 4
        self.flick_effects = []  # their arrows point the old way

    def _show_view(self, side: str) -> None:
        """Turns the board straight to the way `side` last left it."""
        self._turn_board(self.side_views[side] - self.quarter_turns)

    def _draw_rotating_board(self, screen: pygame.Surface, now: float) -> None:
        """The board and its stones mid-turn: turned as one piece, shrunk to stay in its footprint."""
        t = ease_in_out(min((now - self.rotation_start) / ROTATE_TIME, 1.0))
        degrees = 90 * t
        scale = rotation_scale(np.radians(degrees))
        center = np.array(self.board_rect.center, dtype=float)

        lift = BOARD_SHADOW_OFFSET + ROTATE_LIFT * np.sin(np.pi * t)
        shadow = pygame.transform.rotozoom(self.shadow, degrees, scale)
        screen.blit(shadow, shadow.get_rect(center=center + (0, lift)))

        padding = BOARD_LAYER_PADDING
        layer = pygame.Surface((BOARD_SIZE + 2 * padding,) * 2, pygame.SRCALPHA)
        layer.blit(self.board, (padding, padding))
        self._draw_speed_trails(layer, now, (padding, padding))
        self._draw_stones(layer, (padding, padding))
        layer = pygame.transform.rotozoom(layer, degrees, scale)
        screen.blit(layer, layer.get_rect(center=center))

    # --- network match --------------------------------------------------------------------------

    def _to_upright(self, point, direction: bool = False) -> list[float]:
        """Board pixels as shown (or a `direction` vector) -> the same on the upright board, the
        frame both players share. Undoes each left quarter turn with a right one."""
        x, y = float(point[0]), float(point[1])
        for _ in range(self.quarter_turns):
            x, y = (-y, x) if direction else (BOARD_SIZE - y, x)
        return [x, y]

    def _from_upright(self, point, direction: bool = False) -> np.ndarray:
        """The inverse of _to_upright: upright board -> board as shown here."""
        x, y = float(point[0]), float(point[1])
        for _ in range(self.quarter_turns):
            x, y = (y, -x) if direction else (y, BOARD_SIZE - x)
        return np.array([x, y])

    def _send_shot(self, hit: Hit, power: float) -> None:
        self.network.client.send({
            "type": "shot",
            "stone": hit.stone.number,
            "contact": self._to_upright(hit.contact),
            "velocity": self._to_upright(hit.velocity, direction=True),
            "power": power,
        })

    def _send_settle(self) -> None:
        """Where this player's shot left every stone: the other board takes these positions."""
        stones = [
            [stone.number, stone.color, *self._to_upright(stone.position)]
            for stone in self.stones.stones if stone.on_board
        ]
        self.network.client.send({"type": "settle", "stones": stones})

    def _poll_network(self, now: float) -> None:
        for message in self.network.client.poll():
            kind = message.get("type")
            try:
                if kind == "shot" and self.phase == "remote" and self.pending_settle is None:
                    self._apply_remote_shot(message, now)
                elif kind == "settle" and self.phase == "remote":
                    self.pending_settle = (now, list(message["stones"]))
                elif kind == "restart" and self.phase == "over" and self.network_note is None:
                    self.reset_stones()
                elif kind in ("peer_left", "disconnected") and self.network_note is None:
                    self.network_note = "상대가 나갔습니다" if kind == "peer_left" else "서버와 연결이 끊겼습니다"
                    if self.result is not None:
                        self.result.restart_enabled = False  # no one left to play again with
                    if self.phase != "over":
                        self._set_phase("over")
            except (KeyError, TypeError, ValueError, IndexError):
                continue  # a malformed message; the next settle puts the boards back in step

    def _apply_remote_shot(self, message: dict, now: float) -> None:
        number = int(message["stone"])
        stone = next((s for s in self.stones.stones if s.number == number and s.on_board), None)
        if stone is None:
            return
        velocity = self._from_upright(message["velocity"], direction=True)
        contact = self._from_upright(message["contact"])
        power = float(message["power"])
        stone.body.velocity = type(stone.body.velocity)(*velocity)
        hit = Hit(stone, contact, velocity)
        self.flick_effects.append((now, power, [], hit, SIDE_HAND_COLORS[self.turn][0]))
        self._play_launch(hit, power)
        self._check_power_impact(hit, power)
        self._start_recording(now, stone.color)
        if power >= SPEED_TRAIL_MIN_POWER:
            self._start_speed_trail(hit, now)

    def _apply_settle(self, stones: list) -> None:
        """Rebuilds the board from the shooter's final positions."""
        self.stones.clear()
        self.speed_trails = []
        for number, color, x, y in stones:
            self.stones.add_stone(str(color), tuple(self._from_upright((x, y))), int(number))

    def _draw_network_note(self, screen: pygame.Surface) -> None:
        """Why the match stopped, over the board, until the player goes back to the menu."""
        if self.network_note is None or self.result is not None:
            return
        text = self.note_font.render(self.network_note, True, TURN_TEXT_COLOR)
        button = self._note_menu_button()
        box = pygame.Rect(0, 0, max(text.get_width(), button.width) + 80, 200)
        box.midbottom = (button.centerx, button.bottom + 24)
        note = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(note, (23, 11, 5, 215), note.get_rect(), border_radius=20)
        note.blit(text, text.get_rect(center=(box.width // 2, 50)))
        screen.blit(note, box)

        hovered = self.pointed == "menu"
        fill = (88, 49, 29) if hovered else (43, 23, 14)
        pygame.draw.rect(screen, fill, button, border_radius=16)
        border = BEGINNER_ON_COLOR if hovered else (129, 85, 48)
        pygame.draw.rect(screen, border, button, width=3 if hovered else 2, border_radius=16)
        label = self.badge_font.render("메뉴로", True, BEGINNER_ON_COLOR if hovered else TURN_TEXT_COLOR)
        screen.blit(label, label.get_rect(center=button.center))

    def _note_menu_button(self) -> pygame.Rect:
        """The menu button in the note shown when a network match stops."""
        button = pygame.Rect(0, 0, 240, 72)
        button.center = (self.board_rect.centerx, self.board_rect.centery + 40)
        return button

    # --- slow-motion replay ---------------------------------------------------------------------

    def _start_recording(self, now: float, shooter: str) -> None:
        """Starts recording the stones for a replay of `shooter`'s (a color) shot, unless a shot
        is already being recorded."""
        if self.recording is None:
            self.recording = ShotRecording(now, self.stones.stones, shooter)

    def _update_replay(self, now: float) -> None:
        """Records the shot under way; once its stones settle, replays it in slow motion if it
        knocked enough stones off (see ShotRecording.worth_replaying). Ends the replay when it is over."""
        if self.recording is not None:
            self.recording.capture(now, self.stones.stones)
            if self.stones.settled:
                recording, self.recording = self.recording, None
                if recording.worth_replaying:
                    self.replay = Replay(recording, now, self.replay_font)
        if self.replay is not None and self.replay.finished(now):
            self.replay = None
            # The next turn starts REPLAY_TURN_PAUSE after the replay instead of the usual TURN_PAUSE.
            self.phase_start = now - TURN_PAUSE + REPLAY_TURN_PAUSE

    # --- turns ----------------------------------------------------------------------------------

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_start = time.perf_counter()

    def _update_turn(self, now: float) -> None:
        if self.replay is not None:
            return  # the next turn waits for the replay
        elapsed = now - self.phase_start
        if self.phase == "settle":
            if not self.stones.settled:
                self.phase_start = now  # wait TURN_PAUSE after the last stone stops
            elif elapsed >= TURN_PAUSE:
                if self.network is not None:
                    self._send_settle()
                self._end_turn()
        elif self.phase == "remote" and self.pending_settle is not None:
            received, stones = self.pending_settle
            if self.stones.settled or now - received >= SETTLE_GRACE:
                self.pending_settle = None
                self._apply_settle(stones)
                self._end_turn()
        elif self.phase == "cpu_think":
            if self.planner is None:
                self.planner = CpuPlanner(self.stones, CPU_SIDE, PLAYER_SIDE, self.difficulty)
            if self.cpu_shot is None:
                self.cpu_shot = self.planner.step()
            if self.cpu_shot is not None and elapsed >= CPU_THINK_TIME:
                self.planner = None
                self._set_phase("cpu_aim")
        elif self.phase == "cpu_aim" and elapsed >= CPU_AIM_TIME:
            shot, self.cpu_shot = self.cpu_shot, None
            hit = self.stones.strike(shot.stone, shot.direction, shot.power)
            self.flick_effects.append((now, shot.power, [], hit, HAND_COLOR))
            self._play_launch(hit, shot.power)
            self._check_power_impact(hit, shot.power)
            self._start_recording(now, shot.stone.color)
            self._set_phase("settle")

    def _end_turn(self) -> None:
        black, white = self.stones.count(PLAYER_SIDE), self.stones.count(CPU_SIDE)
        if black == 0 or white == 0:
            self.winner = None if black == white else (PLAYER_SIDE if black else CPU_SIDE)
            counts = {PLAYER_SIDE: black, CPU_SIDE: white}
            if self.network is not None:
                outcome = DRAW if self.winner is None else VICTORY if self.winner == self.my_side else DEFEAT
                self.result = ResultScreen(
                    outcome, SCREEN_SIZE, KOREAN_FONTS, counts, self.stone_images, opponent="상대"
                )
            elif self.two_player:
                outcome = DRAW if self.winner is None else VICTORY
                self.result = ResultScreen(
                    outcome, SCREEN_SIZE, KOREAN_FONTS, counts, self.stone_images, winner=self.winner
                )
            else:
                outcome = {PLAYER_SIDE: VICTORY, CPU_SIDE: DEFEAT}.get(self.winner, DRAW)
                self.result = ResultScreen(
                    outcome, SCREEN_SIZE, KOREAN_FONTS, counts, self.stone_images, self.difficulty
                )
            self._set_phase("over")
            return
        self.turn = CPU_SIDE if self.turn == PLAYER_SIDE else PLAYER_SIDE
        if self.network is not None:
            self._set_phase("player" if self.turn == self.my_side else "remote")
        elif self.two_player:
            self._show_view(self.turn)
            self.pose_cleaner.reset()  # the other player's hand
            self._set_phase("player")
        else:
            self._set_phase("cpu_think" if self.turn == CPU_SIDE else "player")

    def _hand_colors(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """(skeleton/arrow/text color, sleeve color) of the hand now playing."""
        if self.network is not None:
            return SIDE_HAND_COLORS[self.my_side]  # the only hand at this camera
        return SIDE_HAND_COLORS[self.turn] if self.two_player else (HAND_COLOR, HAND_SLEEVE_COLOR)

    # --- drawing --------------------------------------------------------------------------------

    def _draw_stones(self, screen: pygame.Surface, origin: tuple[int, int], stones: list | None = None) -> None:
        """Draws the stones (the live ones unless `stones` is given) with the board's top-left
        corner at `origin` on `screen`."""
        if stones is None:
            stones = self.stones.stones
        # The table light comes from the upper right.
        shadow_rect = self.stone_shadow.get_rect()
        for stone in stones:
            if stone.on_board:
                x, y = origin + stone.position
                shadow_rect.center = (x - 7, y + 9)
                screen.blit(self.stone_shadow, shadow_rect)
        for stone in stones:
            center = origin + stone.position
            image = self.stone_images[stone.color]
            if stone.falling is not None:
                # Drop off the board edge: shrink and fade out.
                t = min(stone.falling / FALL_TIME, 1.0)
                image = pygame.transform.smoothscale_by(image, 1 - 0.45 * t)
                image.set_alpha(round(255 * (1 - t)))
            screen.blit(image, image.get_rect(center=center))

    def _draw_counters(self, screen: pygame.Surface, stones: list | None = None) -> None:
        """The stones each side has left: the live ones unless `stones` is given (a replay's)."""
        if stones is None:
            stones = self.stones.stones
        for side, x in zip(STONE_CROPS, (247, 1673)):
            panel = self.counter_panel.get_rect(midtop=(x, 619))
            screen.blit(self.counter_panel, panel)
            if self.turn_based and self.phase != "over" and side == self.turn:
                # The panel surface has 8 px of drop shadow below the frame itself.
                frame = pygame.Rect(panel.left - 4, panel.top - 4, panel.width + 8, panel.height)
                pygame.draw.rect(screen, ACTIVE_PANEL_COLOR, frame, width=4, border_radius=21)
            label = self.labels[side]
            screen.blit(label, label.get_rect(center=(x, panel.top + 34)))
            stone = self.stone_images[side]
            remaining = sum(1 for s in stones if s.color == side and s.on_board)
            count = self.count_font.render(str(remaining), True, (255, 242, 217))
            row_width = stone.get_width() + 8 + count.get_width()
            stone_rect = stone.get_rect(midleft=(x - row_width // 2, panel.top + 108))
            screen.blit(stone, stone_rect)
            screen.blit(count, count.get_rect(midleft=(stone_rect.right + 8, stone_rect.centery)))

    def _draw_hand(self, screen: pygame.Surface, now: float) -> tuple[Hand | None, np.ndarray | None]:
        """Draws the active hand (other hands in view are ignored); returns it (smoothed) and its
        on-screen points."""
        hands = self.tracker.hands()
        if not hands:
            self.hand_image = None
            if now - self.hand_seen > 1.0:
                self.pose_cleaner.reset()  # the next hand may be someone else's
            return None, None
        self.hand_seen = now
        hand = self.pose_cleaner(hands[0], now)
        points = hand_on_board(hand, self.board_rect)
        charged = self.tracker.is_charged()
        sleeve = self._hand_colors()[1]
        cached = self.hand_image
        # Landmarks only change at the camera's frame rate, so reuse the last image unless
        # the hand moved, the turn passed to the other color, or the charge star is animating.
        if cached is not None and cached[0] is hand and cached[3] == sleeve and not charged and not cached[1]:
            rendered = cached[2]
        else:
            rendered = render_cartoon_hand(
                points, hand.depth, hand.handedness, sleeve, charged, now,
                screen.get_rect(), HAND_SIZE,
            )
            if rendered is not None:
                rendered[0].set_alpha(round(255 * HAND_OPACITY))
        self.hand_image = (hand, charged, rendered, sleeve)
        if rendered is not None:
            screen.blit(*rendered)
        return hand, points

    def _check_power_impact(self, hit: Hit | None, power: float) -> None:
        """Arms the impact burst for the shot's first stone-on-stone collision if it is a power shot:
        a flick at POWER_IMPACT_MIN_POWER or more that, simulating the hit ahead, knocks at least
        one opponent stone off the board."""
        self.power_shot = False
        if hit is None or power < POWER_IMPACT_MIN_POWER:
            return
        self.stones.pop_collisions()  # only collisions from this shot count
        stones = [stone for stone in self.stones.stones if stone.on_board]
        positions = np.array([stone.position for stone in stones], dtype=float)
        velocities = np.array([stone.body.velocity for stone in stones], dtype=float)
        final = simulate(positions, velocities, self.stones.radius, self.stones.size, self.stones.px_per_m)
        fell = np.isnan(final[:, 0])
        self.power_shot = any(off and stone.color != hit.stone.color for stone, off in zip(stones, fell))

    def _play_launch(self, hit: Hit, power: float) -> None:
        power_shot = power >= POWER_SOUND_MIN_POWER
        self.stones.mark_shot(hit.stone, power_shot)
        speed_m = float(np.linalg.norm(hit.velocity)) / self.stones.px_per_m
        play_stone_sound("flick", speed_m, power_shot=power_shot)

    def _update_stone_effects(self, now: float) -> None:
        collisions = self.stones.pop_collisions()
        for collision in collisions:
            play_stone_sound("collision", collision.speed_m, power_shot=collision.from_power_shot)
        for speed in self.stones.pop_fall_speeds():
            play_stone_sound("fall", speed)
        if self.power_shot and collisions:
            self.power_shot = False
            first = collisions[0]
            self.power_impacts.append(PowerImpact(now, self.board_rect.topleft + first.point, first.direction))
        elif not self.stones.moving:
            self.power_shot = False  # the shot ended without touching another stone
        if self.tutorial:
            self._update_tutorial_shot(collisions)

    def _start_speed_trail(self, hit: Hit, now: float) -> None:
        self.speed_trails.append(
            SpeedTrail(now, hit.stone, pygame.Vector2(*hit.contact), pygame.Vector2(*hit.velocity))
        )

    def _draw_speed_trails(self, screen: pygame.Surface, now: float, origin: tuple[int, int]) -> None:
        """Draws the speed trails under the stones; `origin` is where the board's top-left corner is."""
        self.speed_trails = [trail for trail in self.speed_trails if now - trail.started_at < SPEED_TRAIL_TIME]
        for effect in self.speed_trails:
            age = now - effect.started_at
            progress = age / SPEED_TRAIL_TIME
            velocity = pygame.Vector2(*effect.stone.body.velocity)
            if velocity:
                effect.direction = velocity
            direction = effect.direction.normalize()
            angle = -pygame.Vector2(1, 0).angle_to(direction)
            flash_image, trail_image = self.speed_trail_images[effect.stone.color]
            trail = pygame.transform.rotozoom(trail_image, angle, 1.0)
            trail.set_alpha(round(255 * (1 - progress) ** 1.15))
            # The bright end meets the moving stone. The rest of the sprite trails behind it.
            stone_center = pygame.Vector2(*effect.stone.body.position) + origin
            trail_center = stone_center - direction * (trail_image.get_width() / 2)
            screen.blit(trail, trail.get_rect(center=trail_center))

            if age < SPEED_FLASH_TIME:
                flash_progress = age / SPEED_FLASH_TIME
                size = round(SPEED_TRAIL_SIZE * (0.32 + 0.36 * flash_progress))
                flash = pygame.transform.smoothscale(flash_image, (size, size))
                flash.set_alpha(round(255 * (1 - flash_progress) ** 1.65))
                screen.blit(flash, flash.get_rect(center=effect.contact + origin))

    def _draw_power_impacts(self, screen: pygame.Surface, now: float) -> None:
        self.power_impacts = [impact for impact in self.power_impacts if not impact.finished(now)]
        for impact in self.power_impacts:
            impact.draw(screen, now)

    def _draw_flicks(self, screen: pygame.Surface, now: float) -> None:
        self.flick_effects = [e for e in self.flick_effects if now - e[0] < FLICK_EFFECT_TIME]
        if not self.flick_effects:
            return
        # Draw on a board-sized transparent layer so arrows fade out and stay inside the board.
        overlay = pygame.Surface(self.board_rect.size, pygame.SRCALPHA)
        for start, power, path, hit, color in self.flick_effects:
            alpha = round(255 * (1 - (now - start) / FLICK_EFFECT_TIME))
            length = FLICK_ARROW_MIN + power * (FLICK_ARROW_MAX - FLICK_ARROW_MIN)
            if hit is None:
                # Missed: show the path the fingertip swept.
                if len(path) > 1:
                    pygame.draw.lines(overlay, (*IGNORED_HAND_COLOR, alpha), False, path, 4)
                continue
            # Hit: show the direction the stone was actually sent, from where it was struck.
            push = hit.velocity / max(float(np.linalg.norm(hit.velocity)), 1e-9)
            draw_arrow(overlay, hit.contact, hit.contact + push * length, (*color, alpha), 6)
        screen.blit(overlay, self.board_rect)

    def _draw_cpu_aim(self, screen: pygame.Surface, now: float) -> None:
        """The computer's chosen stone and a dashed aim line growing toward its target."""
        if self.phase != "cpu_aim" or self.cpu_shot is None:
            return
        shot = self.cpu_shot
        progress = min((now - self.phase_start) / CPU_AIM_TIME, 1.0)
        center = self.board_rect.topleft + shot.stone.position
        pygame.draw.circle(screen, CPU_AIM_COLOR, center, STONE_RADIUS + 5, 3)
        length = (FLICK_ARROW_MIN + shot.power * (FLICK_ARROW_MAX - FLICK_ARROW_MIN)) * progress
        start = center + shot.direction * (STONE_RADIUS + 8)
        draw_dashed(screen, start, start + shot.direction * length, CPU_AIM_COLOR, 4)

    def _draw_turn(self, screen: pygame.Surface, now: float) -> None:
        """Whose turn it is, above the board (the result screen covers it once the match is over)."""
        if not self.turn_based:
            return
        color = TURN_TEXT_COLOR
        if self.network_note is not None:
            message = self.network_note
        elif self.phase == "over":
            message = "게임 종료"
        elif self.network is not None:
            color = SIDE_HAND_COLORS[self.turn][0]
            if self.turn != self.my_side:
                message = f"상대 차례 ({self.turn})"
            else:
                message = f"내 차례 ({self.turn})" if self.phase == "player" else "돌이 멈추길 기다리는 중..."
        elif self.two_player:
            message = f"{self.turn} 차례" if self.phase == "player" else "돌이 멈추길 기다리는 중..."
            color = self._hand_colors()[0]
        elif self.turn == PLAYER_SIDE:
            message = "내 차례 (흑돌)" if self.phase == "player" else "돌이 멈추길 기다리는 중..."
        else:
            dots = "." * (1 + int(now * 3) % 3)
            thinking = " - 생각 중" + dots if self.phase == "cpu_think" else ""
            message = f"컴퓨터 차례 (백돌, 난이도 {self.difficulty}){thinking}"
        text = self.turn_font.render(message, True, color)
        screen.blit(text, text.get_rect(center=(self.board_rect.centerx, self.board_rect.top // 2)))

    def _draw_status(self, screen: pygame.Surface, top: int) -> None:
        """Hand-tracking status under the webcam panel."""
        hand_color = self._hand_colors()[0]
        lines = []
        for hand in self.tracker.hands():
            def dist(t: int) -> str:
                depth = hand.thumb_distance_3d(t)
                return f"{hand.thumb_distance(t):.2f}/{depth:.2f}" if depth is not None else f"{hand.thumb_distance(t):.2f}"
            distances = "  ".join(f"{n} {dist(t)}" for n, t in FLICK_FINGERS.items())
            state = "CHARGED" if self.tracker.is_charged() else "ready"
            lines.append((f"Playing: {hand.handedness} hand  ({state})", hand_color))
            lines.append((f"  thumb dist 2D/3D  {distances}", WEBCAM_TEXT_COLOR))
            if near_frame_edge(hand):
                lines.append(("  Hand at camera edge - move back", CHARGED_COLOR))
        if not lines:
            lines.append(("Waiting for a hand...", WEBCAM_TEXT_COLOR))
        lines.insert(0, (f"Camera: {self.webcam.fps} FPS    Hand tracking: {self.tracker.fps} FPS", WEBCAM_TEXT_COLOR))
        ignored = len(self.tracker.ignored_hands())
        if ignored:
            lines.append((f"  ignoring {ignored} other hand(s)", IGNORED_HAND_COLOR))
        if self.last_hit is not None:
            flick, hit = self.last_hit
            lines.append(("", WEBCAM_TEXT_COLOR))
            lines.append((f"Flick! {flick.finger}  {flick.speed:.2f} m/s  open {flick.opening:.2f}  power {flick.power:.0%}", hand_color))
            if hit is None:
                lines.append(("  missed - the fingertip touched no stone", WEBCAM_TEXT_COLOR))
            else:
                speed = float(np.linalg.norm(hit.velocity)) / self.stones.px_per_m
                slide = self.stones.stop_distance_m(speed) * 100
                lines.append((f"  hit: {speed:.2f} m/s, slides ~{slide:.0f} cm", WEBCAM_TEXT_COLOR))
        if self.tracker.recent_speeds:
            speeds = " ".join(f"{s:.2f}" for s in self.tracker.recent_speeds)
            lines.append((f"  recent m/s: {speeds}", IGNORED_HAND_COLOR))
        now = time.perf_counter()
        rejection = self.tracker.last_rejection(now)
        if rejection is not None:
            lines.append((f"  not a flick: {rejection}", CHARGED_COLOR))
        elif self.slap_note is not None and now - self.slap_note[0] < 2.0:
            lines.append((f"  {self.slap_note[1]}", hand_color))
        elif (swing := self.tracker.slap_progress(now)) is not None:
            lines.append((f"  slap swing {swing:.1f} / {SLAP_DISTANCE} hand sizes", IGNORED_HAND_COLOR))
        lines.append(("slap: turn board   ESC: menu", IGNORED_HAND_COLOR))

        panel = pygame.Rect(0, top, WEBCAM_PANEL_WIDTH, STATUS_PANEL_HEIGHT)
        panel.centerx = self.webcam_panel.center_x
        backdrop = pygame.Surface(panel.size, pygame.SRCALPHA)
        pygame.draw.rect(backdrop, (23, 11, 5, 175), backdrop.get_rect(), border_radius=14)
        screen.blit(backdrop, panel)
        y = panel.top + 14
        for text, color in lines:
            screen.blit(self.status_font.render(text, True, color), (panel.left + 16, y))
            y += 26

    def draw(self, screen: pygame.Surface) -> None:
        now = time.perf_counter()
        dt, self.last_time = now - self.last_time, now
        if self.tracker.pop_slaps():
            self._request_rotation(now)
        self._update_rotation(now)
        flicks = self.tracker.pop_flicks()
        if self.rotation_start is None:  # flicks while the board turns hit nothing
            self._apply_flicks(flicks, now)
        self.stones.update(dt)
        self._update_stone_effects(now)
        if self.network is not None:
            self._poll_network(now)
        self._update_replay(now)
        if self.turn_based:
            self._update_turn(now)

        replay_stones = self.replay.stones_at(now) if self.replay is not None else None
        screen.blit(self.background, (0, 0))
        if self.rotation_start is not None:
            self._draw_rotating_board(screen, now)
        else:
            shadow_center = (self.board_rect.centerx, self.board_rect.centery + BOARD_SHADOW_OFFSET)
            screen.blit(self.shadow, self.shadow.get_rect(center=shadow_center))
            screen.blit(self.board, self.board_rect)
            if replay_stones is not None:
                self._draw_stones(screen, self.board_rect.topleft, replay_stones)
            else:
                self._draw_speed_trails(screen, now, self.board_rect.topleft)
                self._draw_stones(screen, self.board_rect.topleft)
                if self.tutorial:
                    self._draw_tutorial_targets(screen)
        self._draw_cpu_aim(screen, now)
        self._draw_counters(screen, replay_stones)
        self._draw_turn(screen, now)
        self._draw_beginner(screen)
        hand, points = self._draw_hand(screen, now)
        self._draw_guide(screen, hand, points)
        self._update_pointer(hand, now)
        self._draw_flicks(screen, now)
        self._draw_beginner_note(screen, now)
        self._draw_network_note(screen)
        panel_bottom = self.webcam_panel.draw(screen, self._hand_colors()[0])
        self._draw_status(screen, panel_bottom + 16)
        controls = self.tutorial_panels[self.tutorial_stage] if self.tutorial else self.controls_panel
        screen.blit(controls, self.controls_rect)
        if self.result is not None:
            self.result.hovered = self.pointed
            self.result.draw(screen, now)
        self._draw_power_impacts(screen, now)
        if self.replay is not None:
            self.replay.draw_label(screen, now)
        self._draw_pointer(screen, now)  # on top of everything, the result screen's buttons included

    def close(self) -> None:
        if self.result is not None:
            self.result.close()
        if self.network is not None:
            self.network.client.close()  # the other player is told this one left
        self.tracker.close()
        self.webcam.close()
