"""Exceptions raised by the client."""

from __future__ import annotations

__all__ = [
    "ArborError",
    "ArborTimeoutError",
    "ClientClosedError",
    "ConfigError",
    "ConnectError",
    "ConnectionLostError",
    "FrameTooLargeError",
    "HandshakeError",
    "InvalidRequestError",
    "NoEpisodeError",
    "PredictShareUnsupportedError",
    "ProtocolError",
    "ServerError",
]

MAX_SERVER_MESSAGE = 512


class ArborError(Exception):
    """Base class of every error this package raises."""


class ConfigError(ArborError, ValueError):
    """The configuration is contradictory or unusable."""


class InvalidRequestError(ArborError, ValueError):
    """The request was refused client-side; nothing was sent."""


class NoEpisodeError(InvalidRequestError):
    """An episode id is required, and EPISODE_NONE (0) was given."""

    def __init__(self, message: str = "arbor: an episode id is required (EPISODE_NONE was given)") -> None:
        super().__init__(message)


class ProtocolError(ArborError):
    """The peer sent something that is not valid protocol. The connection is dropped."""


class FrameTooLargeError(ProtocolError):
    """A frame declared a payload above the limit. The connection is dropped before allocating it."""


class ConnectError(ArborError, ConnectionError):
    """Dialing the server, or the TLS handshake, failed."""


class HandshakeError(ArborError):
    """The protocol handshake (Hello, Auth, Capab, Ready) failed; a refused API key lands here."""


class ConnectionLostError(ArborError, ConnectionError):
    """The connection failed in the middle of a request. The request may or may not have applied."""


class ArborTimeoutError(ArborError, TimeoutError):
    """A dial, handshake or request ran past its timeout. The connection is dropped."""


class ClientClosedError(ArborError):
    """The client was closed."""


class PredictShareUnsupportedError(ArborError):
    """The server does not support prediction version 3. Nothing falls back to another read."""


class ServerError(ArborError):
    """An Error (0x31) reply. The connection stays in sync and is reused."""

    def __init__(self, op: int, message: str) -> None:
        self.op = op
        self.message = message
        super().__init__(f"arbor: server error (op 0x{op:02x}): {message}")


def sanitize_server_message(payload: bytes) -> str:
    """Truncates to 512 bytes and replaces control characters and invalid UTF-8 with '?'."""
    text = bytes(payload[:MAX_SERVER_MESSAGE]).decode("utf-8", errors="replace")
    return "".join("?" if _is_control(ch) or ch == "�" else ch for ch in text)


def _is_control(ch: str) -> bool:
    o = ord(ch)
    return o < 0x20 or 0x7F <= o <= 0x9F
