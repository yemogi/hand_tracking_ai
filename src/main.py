from pathlib import Path

import pygame

from main_screen import MainScreen, SCREEN_SIZE
from title_screen import TitleScreen


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def main() -> None:
    pygame.init()
    try:
        screen = pygame.display.set_mode(SCREEN_SIZE, pygame.SCALED)
        pygame.display.set_caption("Hand Tracking Alkkagi")
        title_screen = TitleScreen(ASSETS_DIR)
        active_screen: TitleScreen | MainScreen = title_screen
        clock = pygame.time.Clock()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    if active_screen is not title_screen:
                        active_screen = title_screen
                        pygame.display.set_caption("Hand Tracking Alkkagi")
                        continue
                    if not title_screen.choosing_mode:
                        running = False
                        break
                if active_screen is title_screen:
                    match = title_screen.handle_event(event)
                    if match is not None:
                        mode, stone_count = match
                        active_screen = MainScreen(ASSETS_DIR, stone_count)
                        pygame.display.set_caption(f"Hand Tracking Alkkagi - {mode}")

            if not running:
                break
            active_screen.draw(screen)
            pygame.display.flip()
            clock.tick(60)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
