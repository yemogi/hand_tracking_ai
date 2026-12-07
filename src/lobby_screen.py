"""Network match lobby: the host gets a room code to read out, the guest types it in.

Host:  connecting -> waiting (code shown) -> the guest joins -> the match starts
Guest: typing the code -> connecting -> the host's start message -> the match starts
Any failure shows "error"; Enter tries again, ESC goes back to the menu.
"""

import pygame

from main_screen import CPU_SIDE, KOREAN_FONTS, PLAYER_SIDE, SCREEN_SIZE
from network import PROTOCOL_VERSION, SLOW_CONNECT, NetworkMatch, RelayClient


CODE_DIGITS = 5
DIGIT_KEYS = {getattr(pygame, f"K_{d}"): str(d) for d in range(10)} | {
    getattr(pygame, f"K_KP{d}"): str(d) for d in range(10)
}
CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER)
TEXT_COLOR = (255, 237, 207)
DIM_TEXT_COLOR = (205, 168, 121)
ERROR_COLOR = (255, 140, 110)
ERROR_MESSAGES = {
    "no such room": "방을 찾을 수 없습니다. 코드를 확인해 주세요.",
    "room is full": "이미 대전 중인 방입니다.",
    "bad request": "서버가 요청을 거절했습니다.",
}


class LobbyScreen:
    def __init__(self, background: pygame.Surface, host: bool, stone_count: int | None) -> None:
        self.background = background
        self.host = host
        self.stone_count = stone_count  # the host's choice; the guest learns it from the start message
        self.client: RelayClient | None = None
        self.code = ""
        self.state = ""
        self.error = ""
        self.connect_started = 0  # ticks when the connection attempt began
        self.panel = pygame.Rect(0, 0, 820, 470)
        self.panel.center = (SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2 + 60)
        self.shade = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
        self.shade.fill((17, 9, 5, 150))
        self.title_font = pygame.font.SysFont(KOREAN_FONTS, 44, bold=True)
        self.digit_font = pygame.font.SysFont(KOREAN_FONTS, 76, bold=True)
        self.text_font = pygame.font.SysFont(KOREAN_FONTS, 28, bold=True)
        self.hint_font = pygame.font.SysFont(KOREAN_FONTS, 22, bold=True)
        self._start()

    def _start(self) -> None:
        self.error = ""
        if self.host:
            self.code = ""
            self._connect({"type": "create"})
        else:
            self.state = "typing"

    def _connect(self, request: dict) -> None:
        self._close_client()
        self.client = RelayClient(request)
        self.state = "connecting"
        self.connect_started = pygame.time.get_ticks()

    def _fail(self, message: str) -> None:
        if self.state != "error":
            self.state = "error"
            self.error = message
            self._close_client()

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if self.state == "error" and event.key in CONFIRM_KEYS:
            self._start()
        elif self.state == "typing":
            if event.key in DIGIT_KEYS and len(self.code) < CODE_DIGITS:
                self.code += DIGIT_KEYS[event.key]
            elif event.key == pygame.K_BACKSPACE:
                self.code = self.code[:-1]
            elif event.key in CONFIRM_KEYS and len(self.code) == CODE_DIGITS:
                self._connect({"type": "join", "code": self.code})

    def update(self) -> NetworkMatch | None:
        """Handles what the server sent; returns the match once both players are in."""
        if self.client is None:
            return None
        for message in self.client.poll():
            kind = message.get("type")
            if kind == "created":
                self.code = str(message.get("code", ""))
                self.state = "waiting"
            elif kind == "joined":
                self.state = "joined"
            elif kind == "peer_joined" and self.host:
                self.client.send({"type": "start", "version": PROTOCOL_VERSION, "stone_count": self.stone_count})
                return self._hand_over(PLAYER_SIDE, self.stone_count)
            elif kind == "start" and not self.host:
                if message.get("version") != PROTOCOL_VERSION:
                    self._fail("상대와 게임 버전이 달라 대전할 수 없습니다.")
                    return None
                return self._hand_over(CPU_SIDE, int(message["stone_count"]))
            elif kind == "error":
                reason = str(message.get("reason", ""))
                self._fail(ERROR_MESSAGES.get(reason, f"서버 오류: {reason}"))
            elif kind == "peer_left":
                self._fail("방장이 방을 닫았습니다.")
            elif kind == "disconnected":
                self._fail(f"중계 서버에 연결할 수 없습니다.\n{self.client.url} 서버가 켜져 있는지 확인해 주세요.")
            if self.client is None:
                break
        return None

    def _hand_over(self, side: str, stone_count: int) -> NetworkMatch:
        client, self.client = self.client, None  # the match owns the connection from now on
        return NetworkMatch(client, side, stone_count)

    def _close_client(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def close(self) -> None:
        self._close_client()

    # --- drawing --------------------------------------------------------------------------------

    def _draw_code(self, screen: pygame.Surface, top: int, typing: bool) -> None:
        """The room code as a row of digit boxes; while typing, the next box is highlighted."""
        box, gap = 112, 20
        left = self.panel.centerx - (CODE_DIGITS * box + (CODE_DIGITS - 1) * gap) // 2
        for i in range(CODE_DIGITS):
            rect = pygame.Rect(left + i * (box + gap), top, box, 130)
            current = typing and i == len(self.code)
            pygame.draw.rect(screen, (34, 18, 11), rect, border_radius=16)
            border = (255, 220, 164) if current else (199, 146, 90)
            pygame.draw.rect(screen, border, rect, width=4 if current else 2, border_radius=16)
            if i < len(self.code):
                digit = self.digit_font.render(self.code[i], True, TEXT_COLOR)
                screen.blit(digit, digit.get_rect(center=rect.center))

    def _text(self, screen: pygame.Surface, text: str, y: int, font: pygame.font.Font, color=TEXT_COLOR) -> None:
        surface = font.render(text, True, color)
        screen.blit(surface, surface.get_rect(center=(self.panel.centerx, y)))

    def _draw_waking(self, screen: pygame.Surface, y: int) -> None:
        """While a connection attempt drags on: the free server may be waking from sleep."""
        if self.state == "connecting" and pygame.time.get_ticks() - self.connect_started > SLOW_CONNECT * 1000:
            self._text(screen, "서버가 깨어나는 중일 수 있어요 (최대 1분)", y, self.hint_font, DIM_TEXT_COLOR)

    def draw(self, screen: pygame.Surface) -> None:
        screen.blit(self.background, (0, 0))
        screen.blit(self.shade, (0, 0))
        panel = self.panel
        pygame.draw.rect(screen, (28, 14, 8), panel.move(0, 8), border_radius=24)
        pygame.draw.rect(screen, (55, 31, 20), panel, border_radius=24)
        pygame.draw.rect(screen, (199, 146, 90), panel, width=2, border_radius=24)

        title = "방 만들기" if self.host else "방 참가"
        self._text(screen, title, panel.top + 58, self.title_font)
        dots = "." * (1 + pygame.time.get_ticks() // 400 % 3)
        if self.state == "error":
            lines = self.error.split("\n")
            for i, line in enumerate(lines):
                y = panel.centery - 10 + (i - (len(lines) - 1) / 2) * 44
                self._text(screen, line, round(y), self.text_font, ERROR_COLOR)
            hint = "Enter: 다시 시도     ESC: 메뉴"
        elif self.host:
            if self.state == "waiting":
                self._text(screen, "상대에게 이 코드를 알려 주세요", panel.top + 125, self.text_font, DIM_TEXT_COLOR)
                self._draw_code(screen, panel.top + 160, typing=False)
                self._text(screen, f"상대를 기다리는 중{dots}", panel.top + 345, self.text_font)
            else:
                self._text(screen, f"서버에 연결하는 중{dots}", panel.centery - 10, self.text_font)
                self._draw_waking(screen, panel.centery + 40)
            hint = f"바둑알 {self.stone_count}개 · 방장은 흑돌(선공)     ESC: 메뉴"
        else:
            if self.state == "typing":
                self._text(screen, "방장에게 받은 5자리 코드를 입력하세요", panel.top + 125, self.text_font, DIM_TEXT_COLOR)
                self._draw_code(screen, panel.top + 160, typing=True)
                ready = len(self.code) == CODE_DIGITS
                self._text(screen, "Enter: 참가" if ready else "숫자 키로 입력", panel.top + 345, self.text_font,
                           TEXT_COLOR if ready else DIM_TEXT_COLOR)
            else:
                self._draw_code(screen, panel.top + 140, typing=False)
                self._text(screen, f"방에 들어가는 중{dots}", panel.top + 330, self.text_font)
                self._draw_waking(screen, panel.top + 375)
            hint = "참가자는 백돌(후공)     Backspace: 지우기     ESC: 메뉴"
        self._text(screen, hint, panel.bottom - 40, self.hint_font, DIM_TEXT_COLOR)
