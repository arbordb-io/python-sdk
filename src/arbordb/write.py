"""Upsert and Delete: writing and removing references."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from .errors import InvalidRequestError, ProtocolError
from .terms import TokenWeight, normalize_sparse
from .wire import (
    DEFAULT_REF_TYPE,
    EPISODE_NONE,
    HIT_FIRED,
    OP_DELETE,
    OP_UPSERT,
    U16_MAX,
    Frame,
    check_uint,
    put_dense,
    put_f32,
    put_ref,
    put_u16,
    put_u64,
    to_ref_id,
)

__all__ = ["DeleteRequest", "UpsertRequest", "UpsertResult"]

_UF_DENSE = 0x01
_UF_SPARSE = 0x02
_UF_ISO = 0x04
_UF_PROVENANCE = 0x08
_PF_GENERATED = 0x04
_DF_ISO = 0x01

_UPSERT_ACK_LEN = 9  # {u64 reserved}{u8 flags}


@dataclass
class UpsertRequest:
    """Indexes one reference under ``{ref_type, ref_id}``.

    One reference is one atom: re-upserting it updates it, and Delete removes it.
    """

    #: The reference type; empty means DEFAULT_REF_TYPE ("uuid").
    ref_type: str = ""
    #: The opaque reference id, 1..65535 bytes. A str is sent as UTF-8, a UUID as its 16 bytes.
    ref_id: bytes | str | uuid.UUID = b""
    #: One dense vector in the namespace's model space.
    dense: Sequence[float] = ()
    #: Sparse features (``tokenize``). Sorted by id and merged by the SDK.
    sparse: Sequence[TokenWeight | tuple[int, float]] = ()
    #: Partitions atoms (0 = none). See ``hash_isolation_key``.
    isolation_key: int = 0
    #: Marks the atom as written from the caller's own output (a thought, a summary), not from the
    #: world. The engine stores it and reports it on Search, Recall and Learn; learning does not
    #: read it.
    generated: bool = False
    #: Non-zero fires the atom into that episode once the write is durable, opening the episode on
    #: first touch. EPISODE_NONE (0) fires nothing.
    episode: int = EPISODE_NONE

    def encode(self) -> bytes:
        """The Upsert body: {ref_type}{ref_id}{u8 flags}[u32 dim, dim x f32]
        [u16 n, n x u64 id, n x f32 tf][u64 iso][u8 provenance]."""
        ref_type = self.ref_type or DEFAULT_REF_TYPE
        ref_id = to_ref_id(self.ref_id)
        sparse = normalize_sparse(self.sparse)
        if len(sparse) > U16_MAX:
            raise InvalidRequestError(f"arbor: {len(sparse)} sparse terms exceeds 65535")
        for t in sparse:
            check_uint("a term id", t.id, 64)
        if len(self.dense) > U16_MAX:
            raise InvalidRequestError(f"arbor: embedding of {len(self.dense)} dims exceeds 65535")
        check_uint("isolation_key", self.isolation_key, 64)
        check_uint("episode", self.episode, 64)
        b = bytearray()
        put_ref(b, ref_type, ref_id)
        flags = 0
        if len(self.dense):
            flags |= _UF_DENSE
        if sparse:
            flags |= _UF_SPARSE
        if self.isolation_key:
            flags |= _UF_ISO
        if self.generated:
            flags |= _UF_PROVENANCE
        b.append(flags)
        if flags & _UF_DENSE:
            put_dense(b, self.dense)
        if flags & _UF_SPARSE:
            put_u16(b, len(sparse))
            for t in sparse:
                put_u64(b, t.id)
            for t in sparse:
                put_f32(b, t.weight)
        if flags & _UF_ISO:
            put_u64(b, self.isolation_key)
        if self.generated:
            b.append(_PF_GENERATED)
        return bytes(b)

    def frame(self) -> Frame:
        return Frame(op=OP_UPSERT, episode_id=self.episode, payload=self.encode())


@dataclass(frozen=True, slots=True)
class UpsertResult:
    """What an Upsert reports."""

    #: True when the atom was added to the request's episode; always False without one.
    fired: bool = False


def decode_upsert_ack(p: bytes) -> UpsertResult:
    if len(p) != _UPSERT_ACK_LEN:
        raise ProtocolError(f"arbor: upsert Ack payload of {len(p)} bytes (want {_UPSERT_ACK_LEN})")
    return UpsertResult(fired=p[8] & HIT_FIRED != 0)


@dataclass
class DeleteRequest:
    """Tombstones one reference. Idempotent."""

    ref_type: str = DEFAULT_REF_TYPE
    ref_id: bytes | str | uuid.UUID = b""
    #: The reference's isolation partition (0 = none). A namespace that requires isolation refuses 0.
    isolation_key: int = 0

    def encode(self) -> bytes:
        """{ref_type}{ref_id}[u8 flags = iso, u64 iso]; no trailer when the key is 0."""
        check_uint("isolation_key", self.isolation_key, 64)
        b = bytearray()
        put_ref(b, self.ref_type, to_ref_id(self.ref_id))
        if self.isolation_key:
            b.append(_DF_ISO)
            put_u64(b, self.isolation_key)
        return bytes(b)

    def frame(self) -> Frame:
        return Frame(op=OP_DELETE, payload=self.encode())
