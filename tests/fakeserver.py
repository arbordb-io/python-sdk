"""A scripted in-process ArborDB server for unit tests, in the shape of the Go SDK's fakeServer."""

from __future__ import annotations

import queue
import socket
import ssl
import struct
import threading
from collections.abc import Callable
from pathlib import Path

import arbordb
from arbordb import wire
from arbordb.wire import Frame

FIXTURES = Path(__file__).parent / "fixtures"

Handler = Callable[[Frame], list[Frame]]


def le16(v: int) -> bytes:
    return struct.pack("<H", v)


def le32(v: int) -> bytes:
    return struct.pack("<I", v)


def le64(v: int) -> bytes:
    return struct.pack("<Q", v)


def lef32(v: float) -> bytes:
    return struct.pack("<f", v)


def lef64(v: float) -> bytes:
    return struct.pack("<d", v)


def ref_bytes(t: str, i: str | bytes) -> bytes:
    i = i.encode() if isinstance(i, str) else i
    return le16(len(t)) + t.encode() + le16(len(i)) + i


def read_frame(sock: socket.socket) -> Frame | None:
    def exact(n: int) -> bytes | None:
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    h = exact(wire.HEADER_SIZE)
    if h is None:
        return None
    f, n = wire.parse_header(h)
    if n:
        p = exact(n)
        if p is None:
            return None
        f.payload = p
    return f


class FakeServer:
    """Accepts connections, answers the handshake, records requests and replies via ``handle``.

    ``handle`` returns the frames to send back; ``None`` sends nothing (a stall). A ``raw`` handler
    gets the socket and writes bytes itself.
    """

    def __init__(
        self,
        handle: Handler | None = None,
        *,
        capab: bytes = b"",
        tls: bool = False,
        raw: Callable[[socket.socket, Frame], bool] | None = None,
        handshake: bool = True,
    ) -> None:
        self.handle = handle or (lambda f: [])
        self.raw = raw
        self.capab = capab
        self.handshake = handshake
        self.requests: queue.Queue[Frame] = queue.Queue()
        self.auths: queue.Queue[bytes] = queue.Queue()
        self.accepted = 0
        self._ln = socket.create_server(("127.0.0.1", 0))
        self._tls: ssl.SSLContext | None = None
        if tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(FIXTURES / "test-cert.pem", FIXTURES / "test-key.pem")
            self._tls = ctx
        self._conns: list[socket.socket] = []
        self._stop = False
        self._t = threading.Thread(target=self._accept, daemon=True)
        self._t.start()

    @property
    def addr(self) -> str:
        host, port = self._ln.getsockname()[:2]
        return f"{host}:{port}"

    def _accept(self) -> None:
        while not self._stop:
            try:
                c, _ = self._ln.accept()
            except OSError:
                return
            self.accepted += 1
            if self._tls is not None:
                try:
                    c = self._tls.wrap_socket(c, server_side=True)
                except (ssl.SSLError, OSError):
                    c.close()
                    continue
            self._conns.append(c)
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c: socket.socket) -> None:
        try:
            while True:
                try:
                    f = read_frame(c)
                except (OSError, arbordb.ProtocolError):
                    return
                if f is None:
                    return
                if self.handshake and f.op == wire.OP_HELLO:
                    continue
                if self.handshake and f.op == wire.OP_AUTH:
                    self.auths.put(f.payload)
                    replies = [Frame(op=wire.OP_CAPAB, payload=self.capab)]
                elif self.handshake and f.op == wire.OP_CAPAB:
                    replies = [Frame(op=wire.OP_READY)]
                else:
                    self.requests.put(f)
                    if self.raw is not None:
                        if not self.raw(c, f):
                            return
                        continue
                    replies = self.handle(f)
                    if replies is None:
                        continue
                for r in replies:
                    r.stream_id = f.stream_id
                    c.sendall(r.encode())
        except OSError:
            return
        finally:
            try:
                c.close()
            except OSError:
                pass

    def client(self, **kw) -> arbordb.Client:
        kw.setdefault("plaintext", self._tls is None)
        return arbordb.connect(addr=self.addr, token="tok", namespace="default", **kw)

    def close(self) -> None:
        self._stop = True
        self._ln.close()
        for c in self._conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            c.close()


class SilentListener:
    """Accepts TCP and never answers: a dial succeeds, the handshake hangs."""

    def __init__(self) -> None:
        self._ln = socket.create_server(("127.0.0.1", 0))
        self._held: list[socket.socket] = []
        self._t = threading.Thread(target=self._accept, daemon=True)
        self._t.start()

    def _accept(self) -> None:
        while True:
            try:
                c, _ = self._ln.accept()
            except OSError:
                return
            self._held.append(c)

    @property
    def addr(self) -> str:
        host, port = self._ln.getsockname()[:2]
        return f"{host}:{port}"

    def close(self) -> None:
        self._ln.close()
        for c in self._held:
            c.close()


# --- reply builders ---


def search_hit(score: float, hit: int, t: str, i: str | bytes) -> bytes:
    return bytes(8) + lef32(score) + bytes([hit]) + ref_bytes(t, i)


def search_end(ep: int, returned: int, generated: int) -> bytes:
    return le64(ep) + bytes([returned, generated])


def recall_hit(hit: int, cues: int, t: str, i: str | bytes) -> bytes:
    return bytes(8) + bytes([hit, cues]) + ref_bytes(t, i) + le16(1) + lef64(0.5)


def recall_end(ep: int, outcome: int, carried: int = 0, generated: int = 0, gen_cues: int = 0, capped: int = 0) -> bytes:
    return le64(ep) + bytes([outcome]) + bytes(11) + bytes([capped, carried, generated, gen_cues]) + bytes(2)


def predict_hit(
    rank: int,
    chance: float,
    t: str,
    i: str,
    *,
    kind: int = 4,
    best: int = 0,
    other: int = 0,
    along: int = 0,
    reserved: bytes = bytes(4),
) -> bytes:
    return (
        le16(rank) + bytes([kind]) + lef64(chance) + bytes([best]) + le16(other) + bytes([along]) + reserved
        + ref_bytes(t, i)
    )


def predict_end(
    status: int,
    flags: int,
    generation: int,
    unresolved: int,
    returned: int,
    *,
    direction: int = 0,
    dir_work: int = 0,
    share_work: int = 0,
    budget: int = 4096,
    version: int = 3,
) -> bytes:
    head = (
        bytes([version, 3, status, flags])
        + le64(generation)
        + le64(0)
        + le64(0)
        + le32(0)
        + le16(0) * 3
        + le16(unresolved)
        + le16(returned)
        + le16(direction)
        + le16(dir_work)
    )
    assert len(head) == 46
    tail = le32(share_work) + le32(budget) + lef64(0) + lef64(0) + le32(0) + le32(0)
    return head + tail


def key_status(present: bool, generation: int, iso: int = 0) -> bytes:
    p = bytes([0, 0x16]) + le64(iso) + le64(generation) + bytes([1 if present else 0]) + bytes(7 * 8 + 2 * 4)
    assert len(p) == 83
    return p
