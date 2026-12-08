import sys
from pathlib import Path

import pygame

from game_music import GameMusic
from lobby_screen import LobbyScreen
from main_screen import CLOSE_BUTTON, KOREAN_FONTS, MUSIC_BUTTON, NETWORK_MODE, MainScreen, SCREEN_SIZE
from title_screen import TitleScreen
from webcam import CAMERA_RESOLUTIONS, DEFAULT_CAMERA_RESOLUTION, Webcam


# A PyInstaller build unpacks the bundled files into sys._MEIPASS instead of beside the source.
if getattr(sys, "frozen", False):
    ASSETS_DIR = Path(sys._MEIPASS) / "assets"
else:
    ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


class ExitDialog:
    def __init__(self) -> None:
        width, height = SCREEN_SIZE
        self.close_button = CLOSE_BUTTON.copy()
        self.panel = pygame.Rect(0, 0, 540, 220)
        self.panel.center = (width // 2, height // 2)
        self.yes_button = pygame.Rect(self.panel.centerx - 165, self.panel.bottom - 82, 154, 54)
        self.no_button = self.yes_button.move(176, 0)
        font = pygame.font.SysFont(KOREAN_FONTS, 34, bold=True)
        button_font = pygame.font.SysFont(KOREAN_FONTS, 25, bold=True)
        text_color = (255, 237, 207)
        self.question = font.render("게임을 종료하시겠습니까?", True, text_color)
        self.answers = [button_font.render(text, True, text_color) for text in ("예", "아니오")]
        self.shade = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
        self.shade.fill((17, 9, 5, 164))
        self.background: pygame.Surface | None = None
        self.focus = self.no_button

    def request(self, screen: pygame.Surface) -> None:
        if self.background is None:
            self.background = screen.copy()
            self.focus = self.no_button

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_TAB):
                self.focus = self.no_button if self.focus is self.yes_button else self.yes_button
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.focus is self.yes_button:
                    return True
                self.background = None
            elif event.key == pygame.K_ESCAPE:
                self.background = None
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.yes_button.collidepoint(event.pos):
                return True
            if self.no_button.collidepoint(event.pos):
                self.background = None
        return False

    def draw(self, screen: pygame.Surface) -> None:
        mouse = pygame.mouse.get_pos()
        if self.background is None:
            radius = self.close_button.width // 2
            center = self.close_button.center
            hovered = self.close_button.collidepoint(mouse)
            pygame.draw.circle(screen, (37, 20, 13), (center[0], center[1] + 3), radius)
            pygame.draw.circle(screen, (119, 71, 41) if hovered else (60, 35, 24), center, radius)
            pygame.draw.circle(screen, (228, 184, 123), center, radius, width=2)
            x, y = center
            pygame.draw.line(screen, (255, 237, 207), (x - 8, y - 8), (x + 8, y + 8), width=3)
            pygame.draw.line(screen, (255, 237, 207), (x + 8, y - 8), (x - 8, y + 8), width=3)
            return

        screen.blit(self.background, (0, 0))
        screen.blit(self.shade, (0, 0))
        pygame.draw.rect(screen, (28, 14, 8), self.panel.move(0, 8), border_radius=24)
        pygame.draw.rect(screen, (55, 31, 20), self.panel, border_radius=24)
        pygame.draw.rect(screen, (199, 146, 90), self.panel, width=2, border_radius=24)
        screen.blit(self.question, self.question.get_rect(center=(self.panel.centerx, self.panel.top + 74)))
        for button, answer in zip((self.yes_button, self.no_button), self.answers):
            hovered = button.collidepoint(mouse)
            fill = (134, 78, 46) if hovered else (88, 49, 29)
            border = (255, 220, 164) if hovered or button is self.focus else (189, 136, 85)
            pygame.draw.rect(screen, fill, button, border_radius=15)
            pygame.draw.rect(screen, border, button, width=2, border_radius=15)
            screen.blit(answer, answer.get_rect(center=button.center))


class CameraResolutionMenu:
    def __init__(self, next_button: pygame.Rect) -> None:
        self.size = DEFAULT_CAMERA_RESOLUTION
        self.open = False
        self.font = pygame.font.SysFont(KOREAN_FONTS, 23, bold=True)
        self.detail_font = pygame.font.SysFont(KOREAN_FONTS, 20)
        label_width = max(self.font.size(self._label(size))[0] for size in CAMERA_RESOLUTIONS)
        self.button = pygame.Rect(0, next_button.top, max(240, label_width + 48), next_button.height)
        self.button.right = next_button.left - 10
        self.panel = pygame.Rect(0, self.button.bottom + 8, max(264, self.button.width),
                                 24 + 38 * len(CAMERA_RESOLUTIONS) - 2)
        self.panel.right = self.button.right
        self.rows = [
            pygame.Rect(self.panel.left + 12, self.panel.top + 12 + 38 * index, self.panel.width - 24, 36)
            for index in range(len(CAMERA_RESOLUTIONS))
        ]

    @staticmethod
    def _label(size: tuple[int, int]) -> str:
        return f"카메라  {size[0]}×{size[1]}"

    def handle_event(self, event: pygame.event.Event, webcam: Webcam) -> bool:
        if self.open and event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.open = False
            return True
        if event.type != pygame.MOUSEBUTTONUP or event.button != 1:
            return False
        if self.button.collidepoint(event.pos):
            self.open = not self.open
            return True
        if self.open:
            for size, row in zip(CAMERA_RESOLUTIONS, self.rows):
                if row.collidepoint(event.pos):
                    self.size = size
                    webcam.set_resolution(size)
                    break
            self.open = False
            return True
        return False

    def draw(self, screen: pygame.Surface) -> None:
        mouse = pygame.mouse.get_pos()
        border = (228, 184, 123)
        ink = (255, 237, 207)
        fill = (119, 71, 41) if self.open or self.button.collidepoint(mouse) else (60, 35, 24)
        pygame.draw.rect(screen, fill, self.button, border_radius=12)
        pygame.draw.rect(screen, border, self.button, width=2, border_radius=12)
        label = self.font.render(self._label(self.size), True, ink)
        screen.blit(label, label.get_rect(center=self.button.center))
        if self.open:
            pygame.draw.rect(screen, (45, 26, 19), self.panel, border_radius=12)
            pygame.draw.rect(screen, border, self.panel, width=2, border_radius=12)
            for size, row in zip(CAMERA_RESOLUTIONS, self.rows):
                if size == self.size or row.collidepoint(mouse):
                    pygame.draw.rect(screen, (119, 71, 41), row, border_radius=7)
                suffix = "  선택됨" if size == self.size else ""
                text = self.detail_font.render(f"{size[0]}×{size[1]}{suffix}", True, ink)
                screen.blit(text, text.get_rect(midleft=(row.left + 9, row.centery)))


def enable_dpi_awareness() -> None:
    """Stops Windows display scaling from enlarging the window past the screen edges."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def main() -> None:
    enable_dpi_awareness()
    pygame.init()
    music = GameMusic()
    active_screen: TitleScreen | LobbyScreen | MainScreen | None = None
    beginner = False  # beginner mode carries over from one match to the next
    try:
        screen = pygame.display.set_mode(SCREEN_SIZE, pygame.SCALED)
        pygame.display.set_caption("Hand Tracking Alkkagi")
        title_screen = TitleScreen(ASSETS_DIR)
        exit_dialog = ExitDialog()
        camera_menu = CameraResolutionMenu(MUSIC_BUTTON)
        active_screen = title_screen
        clock = pygame.time.Clock()

        music.start()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    camera_menu.open = False
                    exit_dialog.request(screen)
                    continue
                if exit_dialog.background is not None:
                    if exit_dialog.handle_event(event):
                        running = False
                        break
                    continue
                if (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button == 1
                    and exit_dialog.close_button.collidepoint(event.pos)
                ):
                    camera_menu.open = False
                    exit_dialog.request(screen)
                    continue
                if (
                    isinstance(active_screen, MainScreen)
                    and active_screen.tutorial
                    and event.type == pygame.KEYDOWN
                    and event.key == pygame.K_ESCAPE
                ):
                    camera_menu.open = False
                if isinstance(active_screen, MainScreen) and camera_menu.handle_event(event, active_screen.webcam):
                    continue
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if active_screen is not title_screen:
                        if isinstance(active_screen, MainScreen):
                            beginner = active_screen.beginner
                        active_screen.close()  # stop the webcam, hand tracking and network threads
                        active_screen = title_screen
                        pygame.display.set_caption("Hand Tracking Alkkagi")
                        continue
                    if not title_screen.choosing_mode:
                        running = False
                        break
                if active_screen is title_screen:
                    choice = title_screen.handle_event(event)
                    if choice is not None and choice.mode == NETWORK_MODE:
                        active_screen = LobbyScreen(title_screen.background, choice.host, choice.stone_count)
                        pygame.display.set_caption(f"Hand Tracking Alkkagi - {choice.mode}")
                    elif choice is not None:
                        active_screen = MainScreen(
                            ASSETS_DIR, choice.stone_count, choice.mode, choice.difficulty, beginner,
                            camera_size=camera_menu.size, music=music,
                        )
                        caption = f"{choice.mode} ({choice.difficulty})" if choice.difficulty else choice.mode
                        pygame.display.set_caption(f"Hand Tracking Alkkagi - {caption}")
                else:
                    active_screen.handle_event(event)

            if not running:
                break
            if isinstance(active_screen, MainScreen) and active_screen.wants_menu:
                beginner = active_screen.beginner
                active_screen.close()
                active_screen = title_screen
                pygame.display.set_caption("Hand Tracking Alkkagi")
            if isinstance(active_screen, LobbyScreen):
                network_match = active_screen.update()
                if network_match is not None:
                    active_screen = MainScreen(
                        ASSETS_DIR, network_match.stone_count, NETWORK_MODE, None, beginner, network_match,
                        camera_size=camera_menu.size, music=music,
                    )
            if exit_dialog.background is None:
                active_screen.draw(screen)
                if isinstance(active_screen, MainScreen):
                    camera_menu.draw(screen)
            exit_dialog.draw(screen)
            pygame.display.flip()
            clock.tick(60)
    finally:
        if isinstance(active_screen, (LobbyScreen, MainScreen)):
            active_screen.close()
        music.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
