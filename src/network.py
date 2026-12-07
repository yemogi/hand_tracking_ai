"""Connection to the relay server (server/relay_server.py) for network matches.

The WebSocket runs on a background thread so the game loop never waits on the network: the game
sends with send() and picks up what arrived with poll(), once per frame.

Besides the server's own messages, poll() returns two made up here:
    {"type": "connected"}                       the connection is open and the first request was sent
    {"type": "disconnected", "reason": "..."}   the connection is gone (always the last message)
"""

import json
import os
import queue
import threading
from dataclasses import dataclass

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect


# The shared cloud server (see render.yaml); ALKKAGI_SERVER points a game elsewhere, such as
# ws://localhost:8765 for a server run on this PC during development.
SERVER_URL = os.environ.get("ALKKAGI_SERVER", "wss://alkkagi-relay.onrender.com")
PROTOCOL_VERSION = 1  # bumped when game messages change; both players must match
# The free cloud server sleeps after 15 idle minutes and takes about a minute to wake up.
CONNECT_TIMEOUT = 90.0  # seconds
SLOW_CONNECT = 5.0  # seconds before the lobby says the server may be waking up


class RelayClient:
    def __init__(self, first_message: dict, url: str = SERVER_URL) -> None:
        """Connects to `url` and sends `first_message` ({"type": "create"} or
        {"type": "join", "code": ...}) as soon as the connection opens."""
        self.url = url
        self._first_message = first_message
        self._incoming: queue.Queue[dict] = queue.Queue()
        self._connection: ClientConnection | None = None
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="relay-client", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        reason = "connection closed"
        try:
            with connect(self.url, open_timeout=CONNECT_TIMEOUT, close_timeout=1) as connection:
                self._connection = connection
                if self._closing:
                    return
                connection.send(json.dumps(self._first_message))
                self._incoming.put({"type": "connected"})
                for raw in connection:
                    try:
                        message = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(message, dict):
                        self._incoming.put(message)
        except ConnectionClosed:
            pass
        except (OSError, TimeoutError) as error:
            reason = f"cannot reach the server ({error.__class__.__name__})"
        except Exception as error:  # an invalid URL or handshake; still reported, never raised
            reason = f"connection failed ({error})"
        finally:
            self._connection = None
            self._incoming.put({"type": "disconnected", "reason": reason})

    def send(self, message: dict) -> bool:
        """Sends `message` to the other player through the server; False if not connected."""
        connection = self._connection
        if connection is None:
            return False
        try:
            connection.send(json.dumps(message))
        except ConnectionClosed:
            return False
        return True

    def poll(self) -> list[dict]:
        """Every message that arrived since the last call, oldest first."""
        messages = []
        while True:
            try:
                messages.append(self._incoming.get_nowait())
            except queue.Empty:
                return messages

    def close(self) -> None:
        self._closing = True
        connection = self._connection
        if connection is not None:
            connection.close()


@dataclass
class NetworkMatch:
    """A network match about to start: both players are in the room."""
    client: RelayClient
    side: str  # the color this player flicks; the host plays black and goes first
    stone_count: int
