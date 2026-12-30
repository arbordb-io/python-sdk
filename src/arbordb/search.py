"""Search: a lookup by likeness (keyword, vector, or both combined)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from .errors import InvalidRequestError, ProtocolError
from .ref import Ref, ref_uuid
from .terms import MAX_QUERY_TERMS, MAX_TYPES, normalize_terms
from .wire import (
    EPISODE_NONE,
    HIT_FIRED,
    OP_SEARCH,
    U16_MAX,
    Cursor,
    Frame,
    check_uint,
    put_dense,
    put_terms,
    put_types,
    put_u32,
    put_u64,
    u64_at,
)

__all__ = ["SearchHit", "SearchMode", "SearchRequest", "SearchResult"]

_SF_ISO = 0x01
_SF_MODE_SHIFT = 1
_SF_MODE_MASK = 0x07
_SF_DVEC = 0x10
_SF_TYPES = 0x20

_SEARCH_END_LEN = 10  # {u64 episode_id}{u8 returned}{u8 generated}


class SearchMode(IntEnum):
    """How a Search matches. AUTO picks from what the request carries.

    Ranking by what the engine has learned is not a Search mode: it is Recall.
    """

    #: HYBRID with terms and an embedding, DENSE with an embedding only, SPARSE with terms only.
    AUTO = 0
    #: Keyword: matches the query's terms.
    SPARSE = 1
    #: Vector: matches the query's embedding.
    DENSE = 2
    #: Both combined (keyword only when there is no vector).
    HYBRID = 3

    def wire(self) -> int:
        """The on-the-wire value (AUTO must be resolved first)."""
        return int(self) - 1

    def __str__(self) -> str:
        return self.name.lower()


def check_features(terms: Sequence[int], dim: int) -> list[int]:
    """Normalizes one feature set (a Search's, or a Recall feature cue's)."""
    for t in terms:
        check_uint("a term id", t, 64)
    t = normalize_terms(terms)
    if len(t) > MAX_QUERY_TERMS:
        raise InvalidRequestError(f"arbor: {len(t)} query terms, at most {MAX_QUERY_TERMS}")
    if not t and dim == 0:
        raise InvalidRequestError("arbor: a query needs terms or a dense embedding")
    if dim > U16_MAX:
        raise InvalidRequestError(f"arbor: embedding of {dim} dims exceeds 65535")
    return t


def check_types(types: Sequence[str]) -> None:
    if isinstance(types, str):
        raise InvalidRequestError("arbor: types is a sequence of reference types, not one str")
    if len(types) > MAX_TYPES:
        raise InvalidRequestError(f"arbor: a type filter names at most {MAX_TYPES} types, got {len(types)}")


@dataclass
class SearchRequest:
    """One Search: a lookup by likeness. With ``episode`` it also opens that episode."""

    #: Query term ids (``query_terms`` / ``term_id``). Sorted and deduplicated by the SDK; at most
    #: MAX_QUERY_TERMS. May be empty only with an embedding.
    terms: Sequence[int] = ()
    #: One dense vector in the namespace's model space.
    embedding: Sequence[float] = ()
    mode: SearchMode = SearchMode.AUTO
    #: Caps the results; 0 means the server default (20).
    limit: int = 0
    #: Restricts the search to one partition (0 = none). See ``hash_isolation_key``.
    isolation_key: int = 0
    #: Filters hits by reference type before the limit cut (at most MAX_TYPES).
    types: Sequence[str] = ()
    #: Non-zero opens (or extends) that episode. Returned hits may be added to it, for Learn to teach
    #: on. EPISODE_NONE (0) is a pure read.
    episode: int = EPISODE_NONE

    def _check(self) -> tuple[SearchMode, list[int]]:
        try:
            mode = SearchMode(self.mode)
        except ValueError:
            raise InvalidRequestError(
                f"arbor: unknown search mode {self.mode} (learned ranking is Recall)"
            ) from None
        terms = check_features(self.terms, len(self.embedding))
        check_types(self.types)
        check_uint("limit", self.limit, 32)
        check_uint("isolation_key", self.isolation_key, 64)
        check_uint("episode", self.episode, 64)
        if mode is SearchMode.AUTO:
            if terms and self.embedding:
                mode = SearchMode.HYBRID
            elif self.embedding:
                mode = SearchMode.DENSE
            else:
                mode = SearchMode.SPARSE
        return mode, terms

    def validate(self) -> None:
        """Checks the request against what the server's Search accepts."""
        self._check()

    def encode(self) -> bytes:
        """The Search body: {u16 n, n x u64 term (sorted)}{u32 limit}{u8 flags}[u64 iso]
        [u32 dim, dim x f32][u8 n_types, n_types x (u16 len, type)]."""
        mode, terms = self._check()
        flags = (mode.wire() & _SF_MODE_MASK) << _SF_MODE_SHIFT
        if self.isolation_key:
            flags |= _SF_ISO
        if len(self.embedding):
            flags |= _SF_DVEC
        if self.types:
            flags |= _SF_TYPES
        b = bytearray()
        put_terms(b, terms)
        put_u32(b, self.limit)
        b.append(flags)
        if flags & _SF_ISO:
            put_u64(b, self.isolation_key)
        if flags & _SF_DVEC:
            put_dense(b, self.embedding)
        if flags & _SF_TYPES:
            put_types(b, self.types, MAX_TYPES)
        return bytes(b)

    def frame(self) -> Frame:
        """The wire frame of this Search (stream id left for the transport)."""
        return Frame(op=OP_SEARCH, episode_id=self.episode, payload=self.encode())


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One Search result: the best atom of one distinct reference."""

    ref_type: str
    ref_id: bytes
    #: Orders hits within one Search. Do not compare it across searches or modes, and do not read
    #: it as relevance learned from use.
    score: float
    #: True when the hit was added to the request's episode; always False without one.
    fired: bool = False

    @property
    def ref(self) -> Ref:
        return Ref(self.ref_type, self.ref_id)

    @property
    def uuid(self) -> uuid.UUID | None:
        """``ref_id`` as a UUID when it is exactly 16 bytes, else None."""
        return ref_uuid(self.ref_id)


@dataclass(slots=True)
class SearchResult:
    """The complete Search output."""

    hits: list[SearchHit] = field(default_factory=list)
    #: Echoes the request's episode (0 when the search opened none).
    episode_id: int = EPISODE_NONE
    #: The number of hits whose atom was upserted ``generated``.
    generated: int = 0


def decode_search_hit(p: bytes) -> SearchHit:
    """A Search Result frame: {u64 reserved}{f32 score}{u8 flags}{u16 len, type}{u16 len, id}."""
    c = Cursor(p)
    c.skip(8)
    score = c.f32()
    fired = c.u8() & HIT_FIRED != 0
    ref_type, ref_id = c.ref()
    if not c.ok:
        raise ProtocolError("arbor: truncated search result frame")
    return SearchHit(ref_type=ref_type, ref_id=ref_id, score=score, fired=fired)


def decode_search_end(p: bytes, res: SearchResult) -> None:
    if len(p) != _SEARCH_END_LEN:
        raise ProtocolError(f"arbor: search ResultEnd payload of {len(p)} bytes (want {_SEARCH_END_LEN})")
    res.episode_id = u64_at(p, 0)
    res.generated = p[9]
