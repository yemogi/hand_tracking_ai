"""Relay server for network matches.

Pairs two players by a 5-digit room code and passes their messages to each other. The server never
looks inside game messages: every text message after the first is forwarded as-is to the other
player in the room.

Protocol (JSON text messages over WebSocket):
    client -> server, first message only:
        {"type": "create"}                  open a room; the reply carries its code
        {"type": "join", "code": "12345"}   enter an open room
    server -> client:
        {"type": "created", "code": "12345"}   to the host
        {"type": "joined"}                     to the guest once it is in the room
        {"type": "peer_joined"}                to the host once a guest is in
        {"type": "peer_left"}                  the other player disconnected; the room is gone
        {"type": "error", "reason": "..."}     the request failed; the server then closes the connection

Run:  python server/relay_server.py   (listens on HOST:PORT, default every address, port 8765)
"""

import asyncio
import json
import logging
import os
import secrets
from dataclasses import dataclass
from http import HTTPStatus

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response


HOST = os.environ.get("HOST") or None  # None: every IPv4 and IPv6 address, so "localhost" connects at once
PORT = int(os.environ.get("PORT", "8765"))  # cloud hosts usually set PORT
CODE_DIGITS = 5
MAX_MESSAGE_BYTES = 64 * 1024  # game messages are a few hundred bytes
FIRST_MESSAGE_TIMEOUT = 10.0  # seconds a new connection has to say create or join

log = logging.getLogger("relay")


@dataclass
class Room:
    host: ServerConnection
    guest: ServerConnection | None = None

    def other(self, player: ServerConnection) -> ServerConnection | None:
        return self.guest if player is self.host else self.host


rooms: dict[str, Room] = {}


def new_code() -> str:
    while True:
        code = f"{secrets.randbelow(10**CODE_DIGITS):0{CODE_DIGITS}d}"
        if code not in rooms:
            return code


async def send(player: ServerConnection | None, message: dict | str) -> None:
    if player is None:
        return
    try:
        await player.send(message if isinstance(message, str) else json.dumps(message))
    except ConnectionClosed:
        pass  # its own handler cleans up


async def enter_room(player: ServerConnection) -> str | None:
    """Reads the first message and creates or joins a room; returns the room code, or None after
    sending an error."""
    try:
        request = json.loads(await asyncio.wait_for(player.recv(), FIRST_MESSAGE_TIMEOUT))
    except (TimeoutError, ValueError, TypeError):
        await send(player, {"type": "error", "reason": "bad request"})
        return None
    kind = request.get("type") if isinstance(request, dict) else None

    if kind == "create":
        code = new_code()
        rooms[code] = Room(player)
        await send(player, {"type": "created", "code": code})
        log.info("room %s created (%d open)", code, len(rooms))
        return code

    if kind == "join":
        code = str(request.get("code", ""))
        room = rooms.get(code)
        if room is None:
            await send(player, {"type": "error", "reason": "no such room"})
            return None
        if room.guest is not None:
            await send(player, {"type": "error", "reason": "room is full"})
            return None
        room.guest = player
        await send(player, {"type": "joined"})
        await send(room.host, {"type": "peer_joined"})
        log.info("room %s full", code)
        return code

    await send(player, {"type": "error", "reason": "bad request"})
    return None


async def handle(player: ServerConnection) -> None:
    code = await enter_room(player)
    if code is None:
        return
    try:
        async for message in player:
            room = rooms.get(code)
            if room is None:
                break
            if isinstance(message, str):
                await send(room.other(player), message)  # dropped while the host waits alone
    except ConnectionClosed:
        pass
    finally:
        room = rooms.get(code)
        if room is not None and player in (room.host, room.guest):
            del rooms[code]  # either player leaving ends the match
            other = room.other(player)
            await send(other, {"type": "peer_left"})
            if other is not None:
                await other.close()
            log.info("room %s closed (%d open)", code, len(rooms))


def health_check(connection: ServerConnection, request: Request) -> Response | None:
    """Answers the host's plain HTTP health check on /healthz; every other request goes on to the
    WebSocket handshake."""
    if request.path == "/healthz":
        return connection.respond(HTTPStatus.OK, "OK\n")
    return None


async def main() -> None:
    async with serve(handle, HOST, PORT, max_size=MAX_MESSAGE_BYTES, process_request=health_check) as server:
        log.info("relay server listening on port %d", PORT)
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    asyncio.run(main())
