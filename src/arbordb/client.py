"""The pooled, thread-safe ArborDB client."""

from __future__ import annotations

import dataclasses
import socket
import ssl
import struct
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from . import wire
from .config import Config
from .errors import (
    ArborTimeoutError,
    ClientClosedError,
    ConnectError,
    ConnectionLostError,
    HandshakeError,
    InvalidRequestError,
    NoEpisodeError,
    PredictShareUnsupportedError,
    ProtocolError,
    ServerError,
    sanitize_server_message,
)
from .learn import LearnReport, LearnRequest, decode_episode_ack, decode_learn_ack, episode_frame, record_request
from .predict import (
    KeyStatus,
    PredictShareRequest,
    PredictShareResult,
    decode_key_status,
    decode_predict_end,
    decode_predict_hit,
    observe_status_body,
)
from .recall import RecallRequest, RecallResult, decode_recall_end, decode_recall_hit
from .ref import Ref
from .search import SearchRequest, SearchResult, decode_search_end, decode_search_hit
from .terms import TokenWeight
from .wire import EPISODE_NONE, Frame
from .write import DeleteRequest, UpsertRequest, UpsertResult, decode_upsert_ack

__all__ = ["ArborClient", "Client", "connect"]

_HELLO = struct.pack("<II", wire.PROTOCOL_VERSION, 1)
_CLIENT_CAPAB = b"\x07"
_UNSET: Any = object()


@runtime_checkable
class ArborClient(Protocol):
    """The operations of an ArborDB client, implemented by ``Client`` and ``MockClient``.

    Write application code against this protocol to swap in the mock in tests. Every operation
    takes an optional ``timeout`` in seconds.
    """

    def ping(self, *, timeout: float | None = ...) -> None: ...
    def flush(self, *, timeout: float | None = ...) -> None: ...
    def upsert(
        self,
        id: bytes | uuid.UUID,
        dense: Sequence[float] = (),
        sparse: Sequence[TokenWeight] = (),
        isolation_key: int = 0,
        *,
        timeout: float | None = ...,
    ) -> UpsertResult: ...
    def upsert_atom(self, req: UpsertRequest, *, timeout: float | None = ...) -> UpsertResult: ...
    def delete(self, id: bytes | uuid.UUID, *, isolation_key: int = 0, timeout: float | None = ...) -> None: ...
    def delete_ref(
        self, ref_type: str, ref_id: bytes | str | uuid.UUID, *, isolation_key: int = 0, timeout: float | None = ...
    ) -> None: ...
    def search(self, req: SearchRequest, *, timeout: float | None = ...) -> SearchResult: ...
    def recall(self, req: RecallRequest, *, timeout: float | None = ...) -> RecallResult: ...
    def learn(self, req: LearnRequest, *, timeout: float | None = ...) -> LearnReport: ...
    def open_episode(self, isolation_key: int = 0, *, timeout: float | None = ...) -> int: ...
    def open_episode_id(self, isolation_key: int, episode: int, *, timeout: float | None = ...) -> None: ...
    def record(
        self, refs: Sequence[Ref], isolation_key: int = 0, *, timeout: float | None = ...
    ) -> LearnReport: ...
    def predict_share(self, req: PredictShareRequest, *, timeout: float | None = ...) -> PredictShareResult: ...
    def observe_status(self, isolation_key: int = 0, *, timeout: float | None = ...) -> KeyStatus: ...
    def arql(
        self, query: str, bindings: Mapping[str, Any] | None = None, *, timeout: float | None = ...
    ) -> SearchResult: ...
    def close(self) -> None: ...


class _Conn:
    """One authenticated connection; every read and write honours a monotonic deadline."""

    __slots__ = ("sock",)

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock

    def _arm(self, deadline: float | None) -> None:
        if deadline is None:
            self.sock.settimeout(None)
            return
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("deadline exceeded")
        self.sock.settimeout(left)

    def send(self, data: bytes, deadline: float | None) -> None:
        self._arm(deadline)
        self.sock.sendall(data)

    def _recv_exact(self, n: int, deadline: float | None) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            self._arm(deadline)
            k = self.sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionLostError("arbor: the server closed the connection")
            got += k
        return bytes(buf)

    def read_frame(self, deadline: float | None) -> Frame:
        f, n = wire.parse_header(self._recv_exact(wire.HEADER_SIZE, deadline))
        if n:
            f.payload = self._recv_exact(n, deadline)
        return f

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _expect(f: Frame, req_op: int, want: int) -> Frame:
    if f.op == wire.OP_ERROR:
        raise ServerError(req_op, sanitize_server_message(f.payload))
    if f.op != want:
        raise ProtocolError(f"arbor: expected op 0x{want:02x}, got 0x{f.op:02x}")
    return f


def _min_deadline(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


class Client:
    """A pooled ArborDB client for one namespace.

    Safe to share across threads: each request borrows one connection for exactly one
    request/response, and returns it to the pool only when the exchange ended cleanly (a reply, or
    a ServerError). A timeout or transport failure discards the connection.

    Use ``connect`` (or ``Client.connect``) to create one; it dials and authenticates one
    connection to validate the config. Close it, or use it as a context manager.
    """

    def __init__(self, config: Config) -> None:
        config.validate()
        self._cfg = config
        self._host, self._port = config.host_port()
        self._tls = None if config.plaintext else config.tls_context()
        self._idle: list[_Conn] = []
        self._lock = threading.Lock()
        self._closed = False
        self._stream_id = 0

    @classmethod
    def connect(cls, config: Config | None = None, /, **kwargs: Any) -> Client:
        """Builds the config (or overrides fields of ``config``), then dials and authenticates one
        connection, bounded by ``connect_timeout``, before returning the client."""
        if config is None:
            config = Config(**kwargs)
        elif kwargs:
            config = dataclasses.replace(config, **kwargs)
        client = cls(config)
        client._release(client._dial(None), True)
        return client

    @property
    def config(self) -> Config:
        return self._cfg

    def __repr__(self) -> str:
        return f"arbordb.Client({self._cfg!r})"

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes idle connections; later requests raise ClientClosedError. Idempotent."""
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for c in idle:
            c.close()

    # --- connections ---

    def _next_stream(self) -> int:
        with self._lock:
            self._stream_id = (self._stream_id + 1) & wire.U64_MAX
            return self._stream_id

    def _write(self, conn: _Conn, op: int, episode: int, payload: bytes, deadline: float | None) -> None:
        f = Frame(op=op, stream_id=self._next_stream(), episode_id=episode, payload=payload)
        conn.send(f.encode(), deadline)

    def _dial(self, request_deadline: float | None) -> _Conn:
        limit = self._cfg.dial_timeout()
        deadline = _min_deadline(time.monotonic() + limit, request_deadline)
        addr = self._cfg.addr
        try:
            left = max(deadline - time.monotonic(), 0.001)
            sock = socket.create_connection((self._host, self._port), timeout=left)
        except TimeoutError:
            raise ArborTimeoutError(f"arbor: connecting to {addr} timed out") from None
        except OSError as e:
            raise ConnectError(f"arbor: failed to connect to {addr}: {e}") from e
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self._tls is not None:
                sock.settimeout(max(deadline - time.monotonic(), 0.001))
                try:
                    sock = self._tls.wrap_socket(sock, server_hostname=self._host)
                except TimeoutError:
                    raise
                except (ssl.SSLError, OSError) as e:
                    raise ConnectError(
                        f"arbor: failed to connect to {addr}: {e} (TLS is the default; set "
                        "Config.plaintext only for a local or trusted-network server without TLS)"
                    ) from e
            conn = _Conn(sock)
            self._handshake(conn, deadline)
            return conn
        except TimeoutError:
            sock.close()
            raise ArborTimeoutError(f"arbor: connecting to {addr} timed out") from None
        except ConnectError:
            sock.close()
            raise
        except (ServerError, ProtocolError, ConnectionLostError, OSError) as e:
            sock.close()
            raise HandshakeError(f"arbor: handshake failed: {e}") from e

    def _handshake(self, conn: _Conn, deadline: float | None) -> None:
        """Hello (no reply), Auth{token, namespace}, server Capab (ignored), client Capab, Ready."""
        self._write(conn, wire.OP_HELLO, EPISODE_NONE, _HELLO, deadline)
        auth = bytearray()
        wire.put_str16(auth, self._cfg.token.encode("utf-8"))
        wire.put_str16(auth, self._cfg.namespace.encode("utf-8"))
        self._write(conn, wire.OP_AUTH, EPISODE_NONE, bytes(auth), deadline)
        _expect(conn.read_frame(deadline), wire.OP_AUTH, wire.OP_CAPAB)
        self._write(conn, wire.OP_CAPAB, EPISODE_NONE, _CLIENT_CAPAB, deadline)
        _expect(conn.read_frame(deadline), wire.OP_CAPAB, wire.OP_READY)

    def _acquire(self, deadline: float | None) -> _Conn:
        with self._lock:
            if self._closed:
                raise ClientClosedError("arbor: client is closed")
            if self._idle:
                return self._idle.pop()
        return self._dial(deadline)

    def _release(self, conn: _Conn, reuse: bool) -> None:
        if reuse:
            with self._lock:
                if not self._closed and len(self._idle) < self._cfg.pool_size():
                    self._idle.append(conn)
                    return
        conn.close()

    def _deadline(self, timeout: float | None) -> float | None:
        t = self._cfg.request_timeout if timeout is _UNSET else timeout
        return None if t is None else time.monotonic() + t

    def _exchange(
        self,
        op: int,
        episode: int,
        payload: bytes,
        timeout: float | None,
        body: Callable[[_Conn, float | None], Any],
    ) -> Any:
        """Runs one request on a pooled connection. ``body`` reads the reply; it returns normally
        or raises ServerError only when the connection is still in sync."""
        deadline = self._deadline(timeout)
        conn = self._acquire(deadline)
        reuse = False
        try:
            self._write(conn, op, episode, payload, deadline)
            try:
                out = body(conn, deadline)
            except ServerError:
                reuse = True
                raise
            reuse = True
            return out
        except TimeoutError as e:
            if isinstance(e, ArborTimeoutError):
                raise
            raise ArborTimeoutError(f"arbor: request (op 0x{op:02x}) timed out") from None
        except (ssl.SSLError, OSError) as e:
            if isinstance(e, ConnectionLostError):
                raise
            raise ConnectionLostError(f"arbor: connection failed during op 0x{op:02x}: {e}") from e
        finally:
            self._release(conn, reuse)

    def _round_trip(self, op: int, episode: int, payload: bytes, want: int, timeout: float | None) -> Frame:
        return self._exchange(op, episode, payload, timeout, lambda c, d: _expect(c.read_frame(d), op, want))

    def _stream(
        self,
        op: int,
        episode: int,
        payload: bytes,
        max_hits: int,
        on_result: Callable[[bytes], None],
        timeout: float | None,
    ) -> bytes:
        """Sends one request and feeds each Result frame to ``on_result`` until ResultEnd, whose
        payload it returns. More than ``max_hits`` results, more than MAX_RESPONSE_BYTES in all, or
        any other op is a protocol error that drops the connection."""

        def body(conn: _Conn, deadline: float | None) -> bytes:
            hits = total = 0
            while True:
                f = conn.read_frame(deadline)
                total += len(f.payload)
                if total > wire.MAX_RESPONSE_BYTES:
                    raise ProtocolError(f"arbor: response to op 0x{op:02x} exceeds {wire.MAX_RESPONSE_BYTES} bytes")
                if f.op == wire.OP_RESULT:
                    hits += 1
                    if hits > max_hits:
                        raise ProtocolError(
                            f"arbor: server sent more than the {max_hits} results allowed for op 0x{op:02x}"
                        )
                    on_result(f.payload)
                elif f.op == wire.OP_RESULT_END:
                    return f.payload
                elif f.op == wire.OP_ERROR:
                    raise ServerError(op, sanitize_server_message(f.payload))
                else:
                    raise ProtocolError(f"arbor: unexpected response op 0x{f.op:02x} to op 0x{op:02x}")

        return self._exchange(op, episode, payload, timeout, body)

    # --- ops ---

    def ping(self, *, timeout: float | None = _UNSET) -> None:
        """Checks the connection."""
        self._round_trip(wire.OP_PING, EPISODE_NONE, b"", wire.OP_PONG, timeout)

    def flush(self, *, timeout: float | None = _UNSET) -> None:
        """Returns when the server acknowledges a flush."""
        self._round_trip(wire.OP_FLUSH, EPISODE_NONE, b"", wire.OP_ACK, timeout)

    def upsert(
        self,
        id: bytes | uuid.UUID,
        dense: Sequence[float] = (),
        sparse: Sequence[TokenWeight] = (),
        isolation_key: int = 0,
        *,
        timeout: float | None = _UNSET,
    ) -> UpsertResult:
        """Indexes features under reference ``{DEFAULT_REF_TYPE, id}``. Fires into no episode; use
        ``upsert_atom`` with ``UpsertRequest.episode`` for that."""
        return self.upsert_atom(
            UpsertRequest(ref_id=_uuid_id(id), dense=dense, sparse=sparse, isolation_key=isolation_key),
            timeout=timeout,
        )

    def upsert_atom(self, req: UpsertRequest, *, timeout: float | None = _UNSET) -> UpsertResult:
        """Indexes one atom under the request's reference, firing it into ``req.episode`` if set."""
        f = req.frame()
        ack = self._round_trip(f.op, f.episode_id, f.payload, wire.OP_ACK, timeout)
        return decode_upsert_ack(ack.payload)

    def delete(self, id: bytes | uuid.UUID, *, isolation_key: int = 0, timeout: float | None = _UNSET) -> None:
        """Tombstones reference ``{DEFAULT_REF_TYPE, id}``. Idempotent."""
        self.delete_ref(wire.DEFAULT_REF_TYPE, _uuid_id(id), isolation_key=isolation_key, timeout=timeout)

    def delete_ref(
        self,
        ref_type: str,
        ref_id: bytes | str | uuid.UUID,
        *,
        isolation_key: int = 0,
        timeout: float | None = _UNSET,
    ) -> None:
        """Tombstones reference ``{ref_type, ref_id}`` in partition ``isolation_key`` (0 = none).
        Idempotent. A namespace that requires isolation refuses 0."""
        f = DeleteRequest(ref_type=ref_type, ref_id=ref_id, isolation_key=isolation_key).frame()
        self._round_trip(f.op, EPISODE_NONE, f.payload, wire.OP_ACK, timeout)

    def search(self, req: SearchRequest, *, timeout: float | None = _UNSET) -> SearchResult:
        """Looks up references by likeness: keyword, vector, or both combined."""
        f = req.frame()
        res = SearchResult()
        end = self._stream(
            f.op, f.episode_id, f.payload, _hit_cap(req.limit), lambda p: res.hits.append(decode_search_hit(p)), timeout
        )
        decode_search_end(end, res)
        return res

    def recall(self, req: RecallRequest, *, timeout: float | None = _UNSET) -> RecallResult:
        """References related to all of the cues together, in context, based on what the engine
        has learned from use. Learned results come first."""
        f = req.frame()
        res = RecallResult()
        end = self._stream(
            f.op, f.episode_id, f.payload, _hit_cap(req.limit), lambda p: res.hits.append(decode_recall_hit(p)), timeout
        )
        decode_recall_end(end, res)
        return res

    def learn(self, req: LearnRequest, *, timeout: float | None = _UNSET) -> LearnReport:
        """Teaches through an episode: what was used, how it went, and when it is over."""
        f = req.frame()
        ack = self._round_trip(f.op, f.episode_id, f.payload, wire.OP_ACK, timeout)
        return decode_learn_ack(ack.payload)

    def open_episode(self, isolation_key: int = 0, *, timeout: float | None = _UNSET) -> int:
        """Opens an empty episode under ``isolation_key`` and returns the id the server minted.

        Nothing is read, written or learned until a later call carries the id; Learn ``drew_on`` or
        ``observed`` then names exactly what the episode records."""
        f = episode_frame(isolation_key, EPISODE_NONE)
        ack = self._round_trip(f.op, f.episode_id, f.payload, wire.OP_ACK, timeout)
        return decode_episode_ack(ack.payload, EPISODE_NONE)

    def open_episode_id(self, isolation_key: int, episode: int, *, timeout: float | None = _UNSET) -> None:
        """``open_episode`` with a client-chosen id (``new_episode_id``). The server refuses an id
        that is open or recently closed, and never joins or reopens it."""
        if episode == EPISODE_NONE:
            raise NoEpisodeError()
        f = episode_frame(isolation_key, episode)
        ack = self._round_trip(f.op, f.episode_id, f.payload, wire.OP_ACK, timeout)
        decode_episode_ack(ack.payload, episode)

    def record(
        self, refs: Sequence[Ref], isolation_key: int = 0, *, timeout: float | None = _UNSET
    ) -> LearnReport:
        """Teaches that the 1..MAX_OBSERVED references in ``refs`` happened together, without a
        Search or Recall. Each must be stored under ``isolation_key``.

        It opens an episode, sends one Learn with ``observed`` and closes it; ``timeout`` bounds the
        whole call. A record that raised may still have been applied, and repeating it can count it
        twice; to retry safely, use ``open_episode`` and repeat the same Learn."""
        req = record_request(refs)
        deadline = self._deadline(timeout)
        req.episode = self.open_episode(isolation_key, timeout=timeout)
        return self.learn(req, timeout=None if deadline is None else deadline - time.monotonic())

    def predict_share(self, req: PredictShareRequest, *, timeout: float | None = _UNSET) -> PredictShareResult:
        """Which references are likely to come next given cue references.

        A pure read that costs more than Recall. A server without it raises
        PredictShareUnsupportedError; nothing is substituted."""
        body = req.encode()
        res = PredictShareResult()
        try:
            end = self._stream(
                wire.OP_PREDICT,
                EPISODE_NONE,
                body,
                wire.MAX_RESULT_HITS,
                lambda p: res.hits.append(decode_predict_hit(p)),
                timeout,
            )
        except ServerError as e:
            if e.message in ("unknown op", "predict version unsupported"):
                raise PredictShareUnsupportedError(
                    f"arbor: this server does not support prediction version 3; nothing is substituted: {e.message}"
                ) from e
            raise
        decode_predict_end(end, res)
        return res

    def observe_status(self, isolation_key: int = 0, *, timeout: float | None = _UNSET) -> KeyStatus:
        """Whether an isolation key has learned state, and its generation. Changes nothing."""
        f = self._round_trip(
            wire.OP_OBSERVE, EPISODE_NONE, observe_status_body(isolation_key), wire.OP_RESULT, timeout
        )
        return decode_key_status(f.payload)

    def arql(
        self, query: str, bindings: Mapping[str, Any] | None = None, *, timeout: float | None = _UNSET
    ) -> SearchResult:
        """Compiles an ARQL search query (``parse_arql``) and runs it as a Search."""
        from .arql import parse_arql

        return self.search(parse_arql(query, bindings), timeout=timeout)


def _hit_cap(limit: int) -> int:
    return wire.MAX_RESULT_HITS if limit == 0 or limit > wire.MAX_RESULT_HITS else limit


def _uuid_id(id: bytes | uuid.UUID) -> bytes:
    if isinstance(id, uuid.UUID):
        return id.bytes
    if isinstance(id, (bytes, bytearray, memoryview)) and len(id) == 16:
        return bytes(id)
    raise InvalidRequestError("arbor: a 16-byte id is 16 bytes or a uuid.UUID")


def connect(config: Config | None = None, /, **kwargs: Any) -> Client:
    """Dials and authenticates one connection, then returns a pooled client.

    Pass a ``Config``, or its fields as keywords (``addr``, ``token``, ``namespace``, ...), or a
    ``Config`` plus keywords overriding some of its fields. The dial and handshake are bounded by
    ``connect_timeout`` (10 seconds by default)."""
    return Client.connect(config, **kwargs)
