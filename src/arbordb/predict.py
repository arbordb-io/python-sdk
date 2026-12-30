"""Predict and learned-state status: the pure reads of what the engine has learned."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from .errors import InvalidRequestError, PredictShareUnsupportedError, ProtocolError
from .ref import Ref, ref_uuid
from .search import check_types
from .terms import MAX_TYPES
from .wire import Cursor, check_uint, put_ref, put_types, put_u32, put_u64, u16_at, u32_at, u64_at

__all__ = [
    "MAX_PREDICT_CUES",
    "MAX_PREDICT_SHARE_WORK",
    "PREDICT_SHARE_VERSION",
    "KeyStatus",
    "PredictDirection",
    "PredictShareHit",
    "PredictShareRequest",
    "PredictShareResult",
    "PredictStatus",
]

#: The prediction request version this SDK speaks.
PREDICT_SHARE_VERSION = 3
#: The most cues one prediction carries.
MAX_PREDICT_CUES = 8
#: The largest work budget one prediction may ask for.
MAX_PREDICT_SHARE_WORK = 4096

_PDF_ISO = 0x01
_PDF_TYPES = 0x02
_PDF_MIN_GEN = 0x04

_PREDICT_END = 46  # the common end fields
_PREDICT_TAIL = 32  # the trailer after them
_PREDICT_READ_KIND = 3  # the only read kind a version 3 reply reports
_PREDICT_HIT_KIND = 4  # the only hit kind a version 3 reply carries
_PREDICT_END_FLAGS = 0x0F  # capped, absent, truncated, not sure
_PE_CAPPED = 0x01
_PE_TRUNCATED = 0x04
_PE_NOT_SURE = 0x08
_HIT_BEST_GUESS = 1
_HIT_ALONGSIDE = 1
_OTHER_MAX = 1000  # other is per mille
_DIR_AT = 42
_DIR_WORK_AT = 44
_SHARE_WORK_AT = 46
_BUDGET_AT = 50

OBSERVE_STATUS_KIND = 0x16
_KEY_STATUS_LEN = 2 + 8 + 8 + 1 + 7 * 8 + 2 * 4
_KEY_STATUS_GEN_AT = 10
_KEY_STATUS_PRESENT_AT = 18


class PredictStatus(IntEnum):
    """Whether a prediction answered, and if not, why."""

    #: The prediction answered. Read ``not_sure`` and ``best_guess`` before acting on a hit.
    ANSWERED = 2
    #: The strongest answers tie, so the prediction declines to pick one.
    AMBIGUOUS = 3
    #: Nothing learned applies to the cues, so the prediction declines.
    NO_INFORMATION = 4
    #: The learned state was older than the request's ``min_generation``; no hits.
    STALE = 5
    #: The work budget ran out before an answer; no hits, and nothing is claimed.
    INCOMPLETE = 6

    def __str__(self) -> str:
        return self.name.lower().replace("_", "-")


class PredictDirection(IntEnum):
    """Whether a prediction points to one answer."""

    #: No single answer is indicated for these cues.
    NONE = 0
    #: Exactly one hit is marked as the best guess.
    AVAILABLE = 1
    #: More than one answer remains.
    AMBIGUOUS = 2
    #: The work budget ran out before an answer was indicated.
    INCOMPLETE = 3
    #: The indicated answer did not fit in the returned hits.
    TRUNCATED = 4

    def __str__(self) -> str:
        return self.name.lower()


@dataclass
class PredictShareRequest:
    """Which references are likely to come next given the cue references.

    A pure read: it opens no episode and changes nothing. It costs more than Recall, and its cost
    grows with how much learned state the cues touch, so prefer Recall on latency-sensitive paths.
    """

    #: 1..MAX_PREDICT_CUES stored references. One stored nowhere under the key is counted in
    #: ``unresolved`` and the rest are read.
    cues: Sequence[Ref] = ()
    #: Partitions the read and resolves the cues.
    isolation_key: int = 0
    #: Limits which reference types may answer (at most MAX_TYPES).
    types: Sequence[str] = ()
    #: When non-zero, answers STALE instead of reading learned state older than this generation
    #: (see ``KeyStatus.generation``).
    min_generation: int = 0
    #: Bounds the read's work, at most MAX_PREDICT_SHARE_WORK; 0 takes the server's default.
    work_budget: int = 0

    def encode(self) -> bytes:
        """{u8 version}{u8 n_cues}{refs}{u8 flags}[u64 iso][type filter][u64 min_generation]
        {u32 work_budget}."""
        cues = list(self.cues)
        if not 1 <= len(cues) <= MAX_PREDICT_CUES:
            raise InvalidRequestError(f"arbor: a predict carries 1..{MAX_PREDICT_CUES} cues, got {len(cues)}")
        check_types(self.types)
        check_uint("work_budget", self.work_budget, 32)
        if self.work_budget > MAX_PREDICT_SHARE_WORK:
            raise InvalidRequestError(
                f"arbor: a predict work budget is at most {MAX_PREDICT_SHARE_WORK}, got {self.work_budget}"
            )
        check_uint("isolation_key", self.isolation_key, 64)
        check_uint("min_generation", self.min_generation, 64)
        b = bytearray([PREDICT_SHARE_VERSION, len(cues)])
        for i, c in enumerate(cues):
            if not isinstance(c, Ref):
                raise InvalidRequestError(f"arbor: predict cue {i} is not a Ref")
            put_ref(b, c.ref_type, c.ref_id)
        flags = 0
        if self.isolation_key:
            flags |= _PDF_ISO
        if self.types:
            flags |= _PDF_TYPES
        if self.min_generation:
            flags |= _PDF_MIN_GEN
        b.append(flags)
        if flags & _PDF_ISO:
            put_u64(b, self.isolation_key)
        if flags & _PDF_TYPES:
            put_types(b, self.types, MAX_TYPES)
        if flags & _PDF_MIN_GEN:
            put_u64(b, self.min_generation)
        put_u32(b, self.work_budget)
        return bytes(b)


@dataclass(frozen=True, slots=True)
class PredictShareHit:
    """One likely next reference with its chance.

    ``chance`` is a multiple of 0.001. Chances are given per type: the chances of one type's
    alternatives add up to at most 1, and ``other`` is what is left over. A hit marked
    ``alongside`` comes with others of its type; its chance is its own and belongs in no sum, so
    never add or rescale the chances of alongside hits. Compare chances only within one prediction.
    """

    rank: int
    ref_type: str
    ref_id: bytes
    #: The chance of this hit, 0 to 1.
    chance: float
    #: True for the one hit the prediction names as its best guess. No hit has it when the result is
    #: ``not_sure``. It is a pick, not a probability: read ``chance`` for that. A best guess can
    #: appear with chance 0 as the final hit, when it is not among the returned chances.
    best_guess: bool = False
    #: The part of this hit's type that is given to no hit, from 0 to 1 in steps of 0.001.
    other: float = 0.0
    #: True when this hit comes with others of its type. Its chance is its own and is in no sum.
    alongside: bool = False

    @property
    def share(self) -> float:
        """The same value as ``chance``. Deprecated: use ``chance``."""
        return self.chance

    @property
    def ref(self) -> Ref:
        return Ref(self.ref_type, self.ref_id)

    @property
    def uuid(self) -> uuid.UUID | None:
        return ref_uuid(self.ref_id)


@dataclass(slots=True)
class PredictShareResult:
    """One prediction. Check ``status`` before reading a hit."""

    status: PredictStatus = PredictStatus.NO_INFORMATION
    #: The likely next references, most likely first.
    hits: list[PredictShareHit] = field(default_factory=list)
    #: Opaque; it increases when learned state for the key changes. Compare it only via
    #: ``min_generation``.
    generation: int = 0
    #: The number of cues that name no stored reference under the key.
    unresolved: int = 0
    #: True when the read was cut at a work bound.
    capped: bool = False
    #: True when there were more answers than ``hits`` holds.
    truncated: bool = False
    #: Whether the prediction points to one answer. When AVAILABLE exactly one hit is the best guess.
    direction: PredictDirection = PredictDirection.NONE
    #: True when there is no best guess: the top chances are tied or nothing is decided. Then no hit
    #: is the best guess, and a caller that must still act should say so rather than treat the
    #: first hit as the answer.
    not_sure: bool = False
    #: Work units the chance read consumed against ``work_budget``.
    share_work: int = 0
    #: Work units the directional read consumed against ``work_budget``.
    direction_work: int = 0
    #: The work budget the server applied, at most MAX_PREDICT_SHARE_WORK.
    work_budget: int = 0


@dataclass(frozen=True, slots=True)
class KeyStatus:
    """The learned-state status of one isolation key."""

    #: True when the key has learned state.
    present: bool = False
    #: Opaque; it increases when learned state for the key changes. Compare it only via
    #: ``min_generation``.
    generation: int = 0


def decode_predict_hit(p: bytes) -> PredictShareHit:
    """{u16 rank}{u8 kind}{f64 chance}{u8 best guess}{u16 other, per mille}{u8 alongside}
    {4 reserved, zero}{u16 len, type}{u16 len, id}."""
    c = Cursor(p)
    rank = c.u16()
    kind = c.u8()
    chance = c.f64()
    best = c.u8()
    other = c.u16()
    along = c.u8()
    reserved = c.take(4)
    ref_type, ref_id = c.ref()
    if not c.ok:
        raise ProtocolError("arbor: truncated predict result frame")
    if c.remaining():
        raise ProtocolError(f"arbor: predict result frame has {c.remaining()} trailing bytes")
    if kind != _PREDICT_HIT_KIND:
        raise ProtocolError(f"arbor: predict hit has unknown kind {kind}")
    if best > _HIT_BEST_GUESS:
        raise ProtocolError(f"arbor: predict hit has unknown best guess value {best}")
    if along > _HIT_ALONGSIDE:
        raise ProtocolError(f"arbor: predict hit has unknown alongside value {along}")
    if other > _OTHER_MAX:
        raise ProtocolError(f"arbor: predict hit has other {other} per mille (at most {_OTHER_MAX})")
    if reserved != bytes(4):
        raise ProtocolError("arbor: predict hit has nonzero reserved bytes")
    return PredictShareHit(
        rank=rank,
        ref_type=ref_type,
        ref_id=ref_id,
        chance=chance,
        best_guess=best == _HIT_BEST_GUESS,
        other=other / 1000,
        alongside=along == _HIT_ALONGSIDE,
    )


def decode_predict_end(p: bytes, r: PredictShareResult) -> None:
    """Reads a prediction ResultEnd into ``r``, whose hits are already collected. Bytes this SDK
    does not report are reserved and skipped."""
    if p and p[0] != PREDICT_SHARE_VERSION:
        raise PredictShareUnsupportedError(
            f"arbor: this server does not support prediction version {PREDICT_SHARE_VERSION}; "
            f"nothing is substituted (server answered version {p[0]})"
        )
    want = _PREDICT_END + _PREDICT_TAIL
    if len(p) != want:
        raise ProtocolError(f"arbor: predict ResultEnd payload of {len(p)} bytes (want {want})")
    if p[1] != _PREDICT_READ_KIND:
        raise ProtocolError(f"arbor: predict ResultEnd has unknown read kind {p[1]}")
    try:
        status = PredictStatus(p[2])
    except ValueError:
        raise ProtocolError(f"arbor: predict ResultEnd has unknown status {p[2]}") from None
    if p[3] & ~_PREDICT_END_FLAGS & 0xFF:
        raise ProtocolError(f"arbor: predict ResultEnd has unknown flags 0x{p[3]:02x}")
    if u16_at(p, 40) != len(r.hits):
        raise ProtocolError(f"arbor: predict ResultEnd counts {u16_at(p, 40)} hits, {len(r.hits)} arrived")
    try:
        direction = PredictDirection(u16_at(p, _DIR_AT))
    except ValueError:
        raise ProtocolError(f"arbor: predict ResultEnd has unknown direction status {u16_at(p, _DIR_AT)}") from None
    best = sum(1 for h in r.hits if h.best_guess)
    if best > 1:
        raise ProtocolError(f"arbor: predict result marks {best} best guesses")
    if (direction is PredictDirection.AVAILABLE) != (best == 1):
        raise ProtocolError("arbor: predict direction status and best guess hit disagree")
    share_work = u32_at(p, _SHARE_WORK_AT)
    dir_work = u16_at(p, _DIR_WORK_AT)
    budget = u32_at(p, _BUDGET_AT)
    if budget > MAX_PREDICT_SHARE_WORK:
        raise ProtocolError(
            f"arbor: predict ResultEnd reports a work budget of {budget} (at most {MAX_PREDICT_SHARE_WORK})"
        )
    if share_work + dir_work > budget:
        raise ProtocolError(
            f"arbor: predict ResultEnd reports {share_work}+{dir_work} work units against a budget of {budget}"
        )
    if status in (PredictStatus.INCOMPLETE, PredictStatus.STALE) and r.hits:
        raise ProtocolError("arbor: an incomplete or stale predict returned hits; refusing the result")
    r.status = status
    r.capped = p[3] & _PE_CAPPED != 0
    r.truncated = p[3] & _PE_TRUNCATED != 0
    r.not_sure = p[3] & _PE_NOT_SURE != 0
    r.generation = u64_at(p, 4)
    r.unresolved = u16_at(p, 38)
    r.direction = direction
    r.share_work, r.direction_work, r.work_budget = share_work, dir_work, budget


def observe_status_body(isolation_key: int) -> bytes:
    """The status read: {u8 kind}{u64 iso}."""
    check_uint("isolation_key", isolation_key, 64)
    b = bytearray([OBSERVE_STATUS_KIND])
    put_u64(b, isolation_key)
    return bytes(b)


def decode_key_status(p: bytes) -> KeyStatus:
    if len(p) != _KEY_STATUS_LEN:
        raise ProtocolError(f"arbor: status payload of {len(p)} bytes (want {_KEY_STATUS_LEN})")
    return KeyStatus(present=p[_KEY_STATUS_PRESENT_AT] != 0, generation=u64_at(p, _KEY_STATUS_GEN_AT))
