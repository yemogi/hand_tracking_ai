import sys
from pathlib import Path

import pygame

from main_screen import MainScreen, SCREEN_SIZE
from title_screen import TitleScreen


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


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
    active_screen: TitleScreen | MainScreen | None = None
    try:
        screen = pygame.display.set_mode(SCREEN_SIZE, pygame.SCALED)
        pygame.display.set_caption("Hand Tracking Alkkagi")
        title_screen = TitleScreen(ASSETS_DIR)
        active_screen = title_screen
        clock = pygame.time.Clock()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if active_screen is not title_screen:
                        if isinstance(active_screen, MainScreen):
                            active_screen.close()  # stop the webcam and hand tracking threads
                        active_screen = title_screen
                        pygame.display.set_caption("Hand Tracking Alkkagi")
                        continue
                    if not title_screen.choosing_mode:
                        running = False
                        break
                if active_screen is title_screen:
                    match = title_screen.handle_event(event)
                    if match is not None:
                        mode, stone_count, difficulty = match
                        active_screen = MainScreen(ASSETS_DIR, stone_count, mode, difficulty)
                        caption = f"{mode} ({difficulty})" if difficulty else mode
                        pygame.display.set_caption(f"Hand Tracking Alkkagi - {caption}")
                elif isinstance(active_screen, MainScreen):
                    active_screen.handle_event(event)

            if not running:
                break
            active_screen.draw(screen)
            pygame.display.flip()
            clock.tick(60)
    finally:
        if isinstance(active_screen, MainScreen):
            active_screen.close()
        pygame.quit()


if __name__ == "__main__":
    main()
