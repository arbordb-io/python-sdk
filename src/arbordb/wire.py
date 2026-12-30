"""ArborDB wire framing and the little-endian body helpers every op shares.

A frame is a 28-byte little-endian header {u32 magic "ARBR", u16 version, u8 op, u8 flags,
u64 stream_id, u64 episode_id, u32 payload_len} followed by the payload.
"""

from __future__ import annotations

import struct
import sys
import uuid
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .errors import FrameTooLargeError, InvalidRequestError, ProtocolError

# Op codes of the ArborDB wire protocol, for custom transports and tests.
OP_HELLO = 0x01
OP_AUTH = 0x02
OP_CAPAB = 0x03
OP_PING = 0x05
OP_UPSERT = 0x10
OP_DELETE = 0x11
OP_LEARN = 0x12
OP_FLUSH = 0x13
OP_EPISODE = 0x16
OP_SEARCH = 0x20
OP_RECALL = 0x24
OP_OBSERVE = 0x26
OP_PREDICT = 0x27
OP_ACK = 0x30
OP_ERROR = 0x31
OP_READY = 0x32
OP_PONG = 0x33
OP_RESULT = 0x35
OP_RESULT_END = 0x36

FRAME_MAGIC = 0x41524252  # "ARBR"
PROTOCOL_VERSION = 1
HEADER_SIZE = 28

#: The episode id meaning "no episode". A Search or Recall with it is a pure read.
EPISODE_NONE = 0

#: The reference type the 16-byte-id convenience methods (``upsert``, ``delete``) address.
DEFAULT_REF_TYPE = "uuid"

#: The largest payload one frame may declare; more is a protocol error and drops the connection.
MAX_FRAME_PAYLOAD = 16 << 20
#: The most payload bytes all frames of one streamed response may carry together.
MAX_RESPONSE_BYTES = 64 << 20
#: The most Result frames one response may carry when the request states no smaller limit.
MAX_RESULT_HITS = 4096

U64_MAX = (1 << 64) - 1
U32_MAX = (1 << 32) - 1
U16_MAX = (1 << 16) - 1

# Search / Recall / Upsert Ack hit flag: the hit was added to the request's episode.
HIT_FIRED = 0x08

_HEADER = struct.Struct("<IHBBQQI")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_F32 = struct.Struct("<f")
_F64 = struct.Struct("<d")
_LITTLE = sys.byteorder == "little"


@dataclass(slots=True)
class Frame:
    """One wire frame."""

    op: int
    flags: int = 0
    stream_id: int = 0
    episode_id: int = 0
    payload: bytes = b""

    def encode(self) -> bytes:
        """Serializes the frame: the 28-byte header, then the payload."""
        return (
            _HEADER.pack(
                FRAME_MAGIC,
                PROTOCOL_VERSION,
                self.op,
                self.flags,
                self.stream_id,
                self.episode_id,
                len(self.payload),
            )
            + self.payload
        )


def parse_header(header: bytes) -> tuple[Frame, int]:
    """Parses a 28-byte header into a payload-less Frame and the declared payload length."""
    magic, version, op, flags, stream_id, episode_id, n = _HEADER.unpack(header)
    if magic != FRAME_MAGIC:
        raise ProtocolError(f"arbor: bad magic: expected 0x{FRAME_MAGIC:08x}, got 0x{magic:08x}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"arbor: unsupported protocol version: {version}")
    if n > MAX_FRAME_PAYLOAD:
        raise FrameTooLargeError(
            f"arbor: frame payload exceeds the maximum: {n} bytes (limit {MAX_FRAME_PAYLOAD})"
        )
    return Frame(op=op, flags=flags, stream_id=stream_id, episode_id=episode_id), n


# --- body encoding (all little-endian) ---


def check_uint(name: str, v: object, bits: int) -> int:
    """Returns v as an int, refusing a bool, a non-int or a value outside 0..2**bits-1."""
    if isinstance(v, bool) or not isinstance(v, int):
        raise InvalidRequestError(f"arbor: {name} must be an int, got {type(v).__name__}")
    if v < 0 or v >> bits:
        raise InvalidRequestError(f"arbor: {name} {v} is outside the u{bits} range")
    return v


def put_u16(b: bytearray, v: int) -> None:
    b += _U16.pack(v)


def put_u32(b: bytearray, v: int) -> None:
    b += _U32.pack(v)


def put_u64(b: bytearray, v: int) -> None:
    b += _U64.pack(v)


def put_f32(b: bytearray, v: float) -> None:
    b += _F32.pack(v)


def put_str16(b: bytearray, s: bytes) -> None:
    if len(s) > U16_MAX:
        raise InvalidRequestError(f"arbor: field of {len(s)} bytes exceeds the u16 length prefix")
    b += _U16.pack(len(s))
    b += s


def to_ref_id(v: object) -> bytes:
    """A reference id as bytes: bytes as is, a str as UTF-8, a uuid.UUID as its 16 raw bytes."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    if isinstance(v, str):
        return v.encode("utf-8")
    if isinstance(v, uuid.UUID):
        return v.bytes
    raise InvalidRequestError(f"arbor: a reference id is bytes, str or uuid.UUID, got {type(v).__name__}")


def put_ref(b: bytearray, ref_type: str, ref_id: bytes) -> None:
    if not ref_type or not ref_id:
        raise InvalidRequestError("arbor: a reference needs a non-empty type and id")
    put_str16(b, ref_type.encode("utf-8"))
    put_str16(b, ref_id)


def dense_bytes(v: Sequence[float]) -> bytes:
    """Packs an embedding as little-endian f32s; an array('f') on a little-endian host is copied as is."""
    if isinstance(v, array) and v.typecode == "f" and _LITTLE:
        return v.tobytes()
    try:
        return struct.pack(f"<{len(v)}f", *v)
    except (struct.error, OverflowError, TypeError) as e:
        raise InvalidRequestError(f"arbor: an embedding is a sequence of finite f32 values: {e}") from None


def put_dense(b: bytearray, v: Sequence[float]) -> None:
    if len(v) > U16_MAX:
        raise InvalidRequestError(f"arbor: embedding of {len(v)} dims exceeds 65535")
    b += _U32.pack(len(v))
    b += dense_bytes(v)


def put_terms(b: bytearray, terms: Sequence[int]) -> None:
    b += _U16.pack(len(terms))
    b += struct.pack(f"<{len(terms)}Q", *terms)


def put_types(b: bytearray, types: Sequence[str], max_types: int) -> None:
    if not types or len(types) > max_types:
        raise InvalidRequestError(f"arbor: a type filter names 1..{max_types} types, got {len(types)}")
    b.append(len(types))
    for t in types:
        put_str16(b, t.encode("utf-8"))


def as_list(v: Iterable[object] | None) -> list:
    return [] if v is None else list(v)


# --- response decoding ---


class Cursor:
    """Reads a response payload; any over-read latches ``ok`` to False and returns zeros."""

    __slots__ = ("p", "off", "ok")

    def __init__(self, p: bytes) -> None:
        self.p = p
        self.off = 0
        self.ok = True

    def _need(self, n: int) -> bool:
        if not self.ok or len(self.p) - self.off < n:
            self.ok = False
            return False
        return True

    def remaining(self) -> int:
        return len(self.p) - self.off

    def u8(self) -> int:
        if not self._need(1):
            return 0
        v = self.p[self.off]
        self.off += 1
        return v

    def u16(self) -> int:
        if not self._need(2):
            return 0
        (v,) = _U16.unpack_from(self.p, self.off)
        self.off += 2
        return v

    def u32(self) -> int:
        if not self._need(4):
            return 0
        (v,) = _U32.unpack_from(self.p, self.off)
        self.off += 4
        return v

    def u64(self) -> int:
        if not self._need(8):
            return 0
        (v,) = _U64.unpack_from(self.p, self.off)
        self.off += 8
        return v

    def f32(self) -> float:
        if not self._need(4):
            return 0.0
        (v,) = _F32.unpack_from(self.p, self.off)
        self.off += 4
        return v

    def f64(self) -> float:
        if not self._need(8):
            return 0.0
        (v,) = _F64.unpack_from(self.p, self.off)
        self.off += 8
        return v

    def skip(self, n: int) -> None:
        if self._need(n):
            self.off += n

    def take(self, n: int) -> bytes:
        if not self._need(n):
            return b""
        v = bytes(self.p[self.off : self.off + n])
        self.off += n
        return v

    def ref(self) -> tuple[str, bytes]:
        t = self.take(self.u16())
        rid = self.take(self.u16())
        return t.decode("utf-8", errors="replace"), rid


def u16_at(p: bytes, off: int) -> int:
    return _U16.unpack_from(p, off)[0]


def u32_at(p: bytes, off: int) -> int:
    return _U32.unpack_from(p, off)[0]


def u64_at(p: bytes, off: int) -> int:
    return _U64.unpack_from(p, off)[0]


def f32_round(v: float) -> float:
    """v as the f32 the wire carries."""
    return _F32.unpack(_F32.pack(v))[0]
