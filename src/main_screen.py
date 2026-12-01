from pathlib import Path

import pygame


SCREEN_SIZE = (1920, 1080)
BACKGROUND_COLOR = (43, 30, 22)
BOARD_SIZE = (930, 930)


class MainScreen:
    def __init__(self, assets_dir: Path) -> None:
        board = pygame.image.load(assets_dir / "alkkagi-board.png").convert_alpha()
        self.board = pygame.transform.smoothscale(board, BOARD_SIZE)
        center = (SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2)
        self.board_rect = self.board.get_rect(center=center)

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
        screen.fill(BACKGROUND_COLOR)
        screen.blit(self.shadow, (0, 0))
        screen.blit(self.board, self.board_rect)
