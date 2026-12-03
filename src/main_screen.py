import time
from pathlib import Path

import cv2
import numpy as np
import pygame

from hand_render import fixed_size_pose, render_cartoon_hand
from hand_tracking import HAND_CONNECTIONS, THUMB_TIP, FLICK_FINGERS, Flick, Hand, HandTracker
from stones import FALL_TIME, Hit, StoneBoard
from webcam import Webcam


SCREEN_SIZE = (1920, 1080)
BACKGROUND_COLOR = (43, 30, 22)
BOARD_SIZE = (930, 930)
WEBCAM_PANEL_WIDTH = 440
WEBCAM_PLACEHOLDER_HEIGHT = 330
WEBCAM_RADIUS = 14
WEBCAM_BORDER_COLOR = (205, 168, 121)
WEBCAM_EMPTY_COLOR = (28, 19, 14)
WEBCAM_TEXT_COLOR = (205, 168, 121)

HAND_COLOR = (110, 200, 255)  # skeleton, flick arrow and status text for both hands
HAND_SLEEVE_COLOR = (66, 132, 214)
# On-board hand size, from the real-world ratio of a go stone to an adult woman's hand,
# fixed whatever the camera distance.
STONE_DIAMETER_PX = 66  # stone diameter measured on the board image at BOARD_SIZE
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
FLICK_ARROW_MIN = 80  # arrow length in board pixels at zero power
FLICK_ARROW_MAX = 380  # arrow length in board pixels at full power

# Stones and the board grid (grid line positions measured on the source board image).
GRID_FIRST = (49.5, 47.5)  # first vertical / horizontal grid line, source image pixels
GRID_LAST = (761.5, 761.5)  # last vertical / horizontal grid line, source image pixels
GRID_LINES = 13
START_COLUMNS = range(4, 9)  # five stones per side on the middle columns
START_ROWS = {"white": 1, "black": 11}

# Making the target stone easy to see.
HAND_OPACITY = 0.72  # the hand is drawn see-through so stones under it stay visible
AIM_RADIUS = 2.4  # stone radii from the aim point within which a stone is marked as the target
                  # (stone radius + fingertip + part of the finger's travel during a flick)
TARGET_COLOR = (255, 236, 120)


def draw_shadow(surface: pygame.Surface, rect: pygame.Rect, radius: int) -> None:
    shadow_rect = rect.move(0, 13)
    for spread, opacity in ((36, 12), (24, 25), (12, 55), (0, 110)):
        pygame.draw.rect(
            surface,
            (0, 0, 0, opacity),
            shadow_rect.inflate(spread, spread),
            border_radius=radius + spread // 2,
        )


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


def draw_arrow(
    screen: pygame.Surface, start: np.ndarray, end: np.ndarray, color: tuple[int, ...], width: int
) -> None:
    pygame.draw.line(screen, color, start, end, width)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1:
        return
    unit = direction / length
    normal = np.array([-unit[1], unit[0]])
    head = width * 4
    pygame.draw.polygon(
        screen, color, [end, end - unit * head + normal * head * 0.6, end - unit * head - normal * head * 0.6]
    )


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
        height = round(WEBCAM_PANEL_WIDTH * frame.shape[0] / frame.shape[1])
        size = (WEBCAM_PANEL_WIDTH, height)
        rgb = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        image = pygame.Surface(size, pygame.SRCALPHA)
        image.blit(pygame.image.frombuffer(rgb.tobytes(), size, "RGB"), (0, 0))
        # Clip the camera image to the panel's rounded corners.
        corners = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.rect(corners, (255, 255, 255, 255), corners.get_rect(), border_radius=WEBCAM_RADIUS)
        image.blit(corners, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        self._source, self._image = frame, image
        return image

    def _draw_overlay(self, screen: pygame.Surface, rect: pygame.Rect, frame_size: tuple[int, int]) -> None:
        scale = rect.width / frame_size[0]
        # Outline where the knuckles move to cover the whole board.
        left, top, side = play_area(frame_size)
        area = pygame.Rect(rect.left + left * scale, rect.top + top * scale, side * scale, side * scale)
        pygame.draw.rect(screen, (255, 255, 255), area, width=1)
        for hand in self.tracker.ignored_hands():
            draw_hand(screen, hand.points * scale + rect.topleft, IGNORED_HAND_COLOR, False, 1)
        for hand in self.tracker.hands():
            pygame.draw.circle(screen, (255, 255, 255), knuckles(hand.points) * scale + rect.topleft, 4)
            draw_hand(screen, hand.points * scale + rect.topleft, HAND_COLOR, self.tracker.is_charged(), 1)

    def draw(self, screen: pygame.Surface) -> None:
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
            self._draw_overlay(screen, rect, (frame.shape[1], frame.shape[0]))
        pygame.draw.rect(screen, WEBCAM_BORDER_COLOR, rect, width=3, border_radius=WEBCAM_RADIUS)


class MainScreen:
    def __init__(self, assets_dir: Path) -> None:
        board = pygame.image.load(assets_dir / "alkkagi-board-empty.png").convert_alpha()
        source_size = board.get_size()
        self.board = pygame.transform.smoothscale(board, BOARD_SIZE)
        center = (SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2)
        self.board_rect = self.board.get_rect(center=center)

        self.shadow = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
        draw_shadow(self.shadow, self.board_rect, 18)

        # Grid line positions in board pixels, for placing stones.
        scale = np.array(BOARD_SIZE) / np.array(source_size)
        first, last = np.array(GRID_FIRST) * scale, np.array(GRID_LAST) * scale
        self.grid_x = np.linspace(first[0], last[0], GRID_LINES)
        self.grid_y = np.linspace(first[1], last[1], GRID_LINES)

        size = (STONE_DIAMETER_PX, STONE_DIAMETER_PX)
        self.stone_images = {
            color: pygame.transform.smoothscale(
                pygame.image.load(assets_dir / f"stone-{color}.png").convert_alpha(), size
            )
            for color in ("black", "white")
        }
        self.stone_shadow = pygame.Surface((STONE_DIAMETER_PX + 8, STONE_DIAMETER_PX + 8), pygame.SRCALPHA)
        pygame.draw.ellipse(self.stone_shadow, (0, 0, 0, 70), self.stone_shadow.get_rect())
        self.stones = StoneBoard(BOARD_SIZE, STONE_DIAMETER_PX)
        self.reset_stones()

        self.webcam = Webcam()
        self.tracker = HandTracker(self.webcam, assets_dir / "models" / "hand_landmarker.task")
        self.font = pygame.font.Font(None, 34)
        self.flicks: list[Flick] = []
        self.last_hit: tuple[Flick, Hit | None] | None = None
        self.hand_image: tuple | None = None  # (hand, charged, rendered image) of the last frame
        self.last_time = time.monotonic()

        # Center the webcam panel in the space to the right of the board.
        panel_center_x = (self.board_rect.right + SCREEN_SIZE[0]) // 2
        self.webcam_panel = WebcamPanel(panel_center_x, self.board_rect.top, self.webcam, self.tracker)

    def reset_stones(self) -> None:
        self.stones.clear()
        for color, row in START_ROWS.items():
            for column in START_COLUMNS:
                self.stones.add_stone(color, (self.grid_x[column], self.grid_y[row]))

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            self.reset_stones()

    # --- flicks -> physics ----------------------------------------------------------------------

    def _apply_flicks(self, flicks: list[Flick]) -> None:
        for flick in flicks:
            # The fingertip is where the drawn (fixed-size) hand had it right before the release.
            origin = hand_on_board(flick.held_hand, self.board_rect)[flick.tip] - self.board_rect.topleft
            hit = self.stones.flick(origin, flick.direction, flick.speed, flick.finger)
            self.last_hit = (flick, hit)

    def _aim_point(self, points: np.ndarray) -> np.ndarray:
        """Where the hand will strike: between the thumb tip and the fingertip held against it."""
        tips = [points[t] for t in FLICK_FINGERS.values()]
        held = min(tips, key=lambda p: float(np.linalg.norm(p - points[THUMB_TIP])))
        return (held + points[THUMB_TIP]) / 2

    def _target_stone(self, aim: np.ndarray):
        local = aim - self.board_rect.topleft
        best, best_distance = None, AIM_RADIUS * self.stones.radius
        for stone in self.stones.stones:
            distance = float(np.linalg.norm(stone.position - local))
            if stone.on_board and distance <= best_distance:
                best, best_distance = stone, distance
        return best

    # --- drawing --------------------------------------------------------------------------------

    def _draw_stones(self, screen: pygame.Surface) -> None:
        for stone in self.stones.stones:
            center = self.board_rect.topleft + stone.position
            image = self.stone_images[stone.color]
            if stone.falling is not None:
                # Drop off the board edge: shrink and fade out.
                t = min(stone.falling / FALL_TIME, 1.0)
                image = pygame.transform.smoothscale_by(image, 1 - 0.45 * t)
                image.set_alpha(round(255 * (1 - t)))
            else:
                screen.blit(self.stone_shadow, self.stone_shadow.get_rect(center=center + (3, 5)))
            screen.blit(image, image.get_rect(center=center))

    def _draw_hand(self, screen: pygame.Surface, now: float) -> np.ndarray | None:
        """Draws the active hand (other hands in view are ignored); returns its on-screen points."""
        hands = self.tracker.hands()
        if not hands:
            self.hand_image = None
            return None
        hand = hands[0]
        points = hand_on_board(hand, self.board_rect)
        charged = self.tracker.is_charged()
        cached = self.hand_image
        # Landmarks only change at the camera's frame rate, so reuse the last image unless
        # the hand moved or the charge star is animating.
        if cached is not None and cached[0] is hand and not charged and not cached[1]:
            rendered = cached[2]
        else:
            rendered = render_cartoon_hand(
                points, hand.depth, hand.handedness, HAND_SLEEVE_COLOR, charged, now,
                screen.get_rect(), HAND_SIZE,
            )
            if rendered is not None:
                rendered[0].set_alpha(round(255 * HAND_OPACITY))
        self.hand_image = (hand, charged, rendered)
        if rendered is not None:
            screen.blit(*rendered)
        return points

    def _draw_target(self, screen: pygame.Surface, points: np.ndarray, now: float) -> None:
        """Marks the stone the hand is about to hit, drawn over the hand so it's never hidden."""
        aim = self._aim_point(points)
        target = self._target_stone(aim)
        charged = self.tracker.is_charged()
        if target is not None:
            center = self.board_rect.topleft + target.position
            pulse = 0.5 + 0.5 * np.sin(now * (14 if charged else 6))
            radius = self.stones.radius + 6 + 3 * pulse
            pygame.draw.circle(screen, (60, 40, 20), center, radius + 2, 5)
            pygame.draw.circle(screen, TARGET_COLOR, center, radius, 4 if charged else 3)
        pygame.draw.circle(screen, (60, 40, 20), aim, 7)
        pygame.draw.circle(screen, TARGET_COLOR if target is not None else (255, 255, 255), aim, 5)

    def _draw_flicks(self, screen: pygame.Surface, now: float) -> None:
        self.flicks = [f for f in self.flicks if now - f.timestamp < FLICK_EFFECT_TIME]
        if not self.flicks:
            return
        # Draw on a board-sized transparent layer so arrows fade out and stay inside the board.
        overlay = pygame.Surface(self.board_rect.size, pygame.SRCALPHA)
        for flick in self.flicks:
            alpha = round(255 * (1 - (now - flick.timestamp) / FLICK_EFFECT_TIME))
            # Start at the drawn fingertip, matching the fixed-size cartoon hand.
            start = hand_on_board(flick.held_hand, self.board_rect)[flick.tip] - self.board_rect.topleft
            length = FLICK_ARROW_MIN + flick.power * (FLICK_ARROW_MAX - FLICK_ARROW_MIN)
            color = (*HAND_COLOR, alpha)
            draw_arrow(overlay, start, start + flick.direction * length, color, 6)
        screen.blit(overlay, self.board_rect)

    def _draw_status(self, screen: pygame.Surface) -> None:
        x = self.webcam_panel.center_x - WEBCAM_PANEL_WIDTH // 2
        y = self.board_rect.top + 300
        lines = []
        for hand in self.tracker.hands():
            distances = "  ".join(f"{n} {hand.thumb_distance(t):.2f}" for n, t in FLICK_FINGERS.items())
            state = "CHARGED" if self.tracker.is_charged() else "ready"
            lines.append((f"Playing: {hand.handedness} hand  ({state})", HAND_COLOR))
            lines.append((f"  thumb dist  {distances}", WEBCAM_TEXT_COLOR))
            if near_frame_edge(hand):
                lines.append(("  Hand at camera edge - move back", CHARGED_COLOR))
        if not lines:
            lines.append(("Waiting for a hand...", WEBCAM_TEXT_COLOR))
        ignored = len(self.tracker.ignored_hands())
        if ignored:
            lines.append((f"  ignoring {ignored} other hand(s)", IGNORED_HAND_COLOR))
        if self.last_hit is not None:
            flick, hit = self.last_hit
            lines.append(("", WEBCAM_TEXT_COLOR))
            lines.append((f"Flick! {flick.handedness} {flick.finger}  {flick.speed:.2f} m/s", HAND_COLOR))
            if hit is None:
                lines.append(("  missed - no stone at the fingertip", WEBCAM_TEXT_COLOR))
            else:
                speed = float(np.linalg.norm(hit.velocity)) / self.stones.px_per_m
                slide = self.stones.stop_distance_m(speed) * 100
                lines.append((f"  hit {hit.stone.color}: {speed:.2f} m/s, slides ~{slide:.0f} cm", WEBCAM_TEXT_COLOR))
        lines.append(("", WEBCAM_TEXT_COLOR))
        lines.append(("R: reset stones", IGNORED_HAND_COLOR))
        for text, color in lines:
            screen.blit(self.font.render(text, True, color or WEBCAM_TEXT_COLOR), (x, y))
            y += 34

    def draw(self, screen: pygame.Surface) -> None:
        now = time.monotonic()
        dt, self.last_time = now - self.last_time, now
        flicks = self.tracker.pop_flicks()
        self._apply_flicks(flicks)
        self.flicks.extend(flicks)
        self.stones.update(dt)

        screen.fill(BACKGROUND_COLOR)
        screen.blit(self.shadow, (0, 0))
        screen.blit(self.board, self.board_rect)
        self._draw_stones(screen)
        points = self._draw_hand(screen, now)
        self._draw_flicks(screen, now)
        if points is not None:
            self._draw_target(screen, points, now)
        self.webcam_panel.draw(screen)
        self._draw_status(screen)

    def close(self) -> None:
        self.tracker.close()
        self.webcam.close()
