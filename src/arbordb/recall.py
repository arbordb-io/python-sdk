"""Recall: references related to all of the cues together, in context, from what was learned."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from .errors import InvalidRequestError, ProtocolError
from .ref import Ref, ref_uuid
from .search import check_features, check_types
from .terms import MAX_TYPES, query_terms
from .wire import (
    EPISODE_NONE,
    HIT_FIRED,
    OP_RECALL,
    Cursor,
    Frame,
    check_uint,
    put_dense,
    put_ref,
    put_terms,
    put_types,
    put_u32,
    put_u64,
    u64_at,
)

__all__ = [
    "MAX_CARRIED",
    "MAX_CUES",
    "Cue",
    "LearningOutcome",
    "RecallHit",
    "RecallLearning",
    "RecallRequest",
    "RecallResult",
]

#: The most cues one Recall may carry.
MAX_CUES = 8
#: The most carried cues one Recall may hold.
MAX_CARRIED = 3

_CUE_FEATURES = 1
_CUE_REFERENCE = 2
_CUE_CARRIED = 3

_RF_ISO = 0x01
_RF_TYPES = 0x02
_RF_NEW_EPISODE = 0x04

# Every hit bit the server sets on a hit that came from learned state rather than from a cue.
_HIT_LEARNED = 0x01 | 0x02 | 0x10
_HIT_GENERATED = 0x04
_HIT_RELATED = 0x10

_RECALL_HIT_HEAD = 8
_RECALL_HIT_TAIL = 10
_RECALL_END_LEN = 26


@dataclass
class Cue:
    """One thing a Recall is about: lookup features (``terms`` and/or ``embedding``) or a stored
    reference (``ref``), never both.

    A feature cue brings in the references that look like it; a reference cue shapes the recall
    around that reference and is never returned.
    """

    #: Term ids (``query_terms`` / ``term_id``); sorted and deduplicated by the SDK, at most 256.
    terms: Sequence[int] = ()
    #: One dense vector in the namespace's model space.
    embedding: Sequence[float] = ()
    #: A reference cue, in the request's isolation partition.
    ref: Ref | None = None
    #: Marks ``ref`` as carried over from an earlier recall in the same conversation: it shapes the
    #: recall like a reference cue and is never returned. At most MAX_CARRIED per recall; needs
    #: ``ref``. Experimental.
    carried: bool = False

    @classmethod
    def text(cls, text: str) -> Cue:
        """A feature cue from text (``query_terms``)."""
        return cls(terms=query_terms(text))

    @classmethod
    def reference(cls, ref_type: str, ref_id: bytes | str | uuid.UUID) -> Cue:
        """A reference cue."""
        return cls(ref=Ref(ref_type, ref_id))

    @classmethod
    def carry(cls, ref_type: str, ref_id: bytes | str | uuid.UUID) -> Cue:
        """A carried reference cue."""
        return cls(ref=Ref(ref_type, ref_id), carried=True)


@dataclass
class RecallRequest:
    """One Recall: references related to all of the cues together, in context, based on what the
    engine has learned from use. Learned results come first, then what the cues found directly.

    A Recall only reads unless it carries an episode (``episode``, or ``new_episode``).
    """

    #: 1..MAX_CUES cues; ``RecallHit.cues`` bit c refers to ``cues[c]``.
    cues: Sequence[Cue] = ()
    #: Caps the results; 0 means the server default (20); the server returns at most 64.
    limit: int = 0
    #: Restricts the recall, and resolves its reference cues, in one partition (0 = none).
    isolation_key: int = 0
    #: Filters hits by reference type before the limit cut (at most MAX_TYPES).
    types: Sequence[str] = ()
    #: Non-zero joins (or opens) that episode on the returned hits, for Learn to teach on.
    episode: int = EPISODE_NONE
    #: Asks the server to mint a fresh episode (``RecallResult.episode_id``). Needs ``episode`` 0.
    new_episode: bool = False

    def _check(self) -> list[list[int] | None]:
        cues = list(self.cues)
        if not 1 <= len(cues) <= MAX_CUES:
            raise InvalidRequestError(f"arbor: a recall carries 1..{MAX_CUES} cues, got {len(cues)}")
        check_uint("episode", self.episode, 64)
        if self.new_episode and self.episode != EPISODE_NONE:
            raise InvalidRequestError(
                "arbor: new_episode asks the server for an episode; episode must be EPISODE_NONE"
            )
        check_types(self.types)
        check_uint("limit", self.limit, 32)
        check_uint("isolation_key", self.isolation_key, 64)
        terms: list[list[int] | None] = []
        carried = 0
        for i, q in enumerate(cues):
            if q.carried:
                if q.ref is None:
                    raise InvalidRequestError(
                        f"arbor: cue {i} is carried but has no ref; only a reference is carried"
                    )
                carried += 1
            if q.ref is not None:
                if len(q.terms) or len(q.embedding):
                    raise InvalidRequestError(f"arbor: cue {i} is a reference and features; a cue is one or the other")
                q.ref.check(f"reference cue {i}")
                terms.append(None)
                continue
            try:
                terms.append(check_features(q.terms, len(q.embedding)))
            except InvalidRequestError as e:
                raise InvalidRequestError(f"cue {i}: {e}") from None
        if carried > MAX_CARRIED:
            raise InvalidRequestError(f"arbor: a recall holds at most {MAX_CARRIED} carried cues, got {carried}")
        return terms

    def validate(self) -> None:
        """Checks the request against what the server's Recall accepts."""
        self._check()

    def encode(self) -> bytes:
        """The Recall body: {u8 n_cues}, per cue {u8 kind} then features {u16 n, n x u64 term,
        u32 dim, dim x f32} or a reference {u16 len, type, u16 len, id}; then {u32 limit}{u8 flags}
        [u64 iso][u8 n_types, n_types x (u16 len, type)]."""
        terms = self._check()
        b = bytearray()
        b.append(len(self.cues))
        for q, t in zip(self.cues, terms):
            if q.ref is not None:
                b.append(_CUE_CARRIED if q.carried else _CUE_REFERENCE)
                put_ref(b, q.ref.ref_type, q.ref.ref_id)
                continue
            b.append(_CUE_FEATURES)
            put_terms(b, t or [])
            put_dense(b, q.embedding)
        put_u32(b, self.limit)
        flags = 0
        if self.isolation_key:
            flags |= _RF_ISO
        if self.types:
            flags |= _RF_TYPES
        if self.new_episode:
            flags |= _RF_NEW_EPISODE
        b.append(flags)
        if flags & _RF_ISO:
            put_u64(b, self.isolation_key)
        if flags & _RF_TYPES:
            put_types(b, self.types, MAX_TYPES)
        return bytes(b)

    def frame(self) -> Frame:
        return Frame(op=OP_RECALL, episode_id=self.episode, payload=self.encode())


@dataclass(frozen=True, slots=True)
class RecallHit:
    """One Recall result. Hits arrive in recall order, which is the answer; there is no score."""

    ref_type: str
    ref_id: bytes
    #: True when the hit came from what the engine has learned rather than directly from a cue.
    #: Learned hits come first.
    learned: bool = False
    #: True when the hit was returned by association rather than as an exact match for the cues
    #: together: show it as a related result, not as the answer.
    related: bool = False
    #: True when the hit's atom was upserted ``generated``.
    generated: bool = False
    #: True when the hit was added to the request's episode; always False without one.
    fired: bool = False
    #: Bit c set when cue c found this hit directly. A learned hit may have no bits set.
    cues: int = 0

    @property
    def ref(self) -> Ref:
        return Ref(self.ref_type, self.ref_id)

    @property
    def uuid(self) -> uuid.UUID | None:
        return ref_uuid(self.ref_id)


class LearningOutcome(IntEnum):
    """Whether what the engine has learned shaped a Recall."""

    #: Learned results were returned.
    APPLIED = 1
    #: The key has learned state, but nothing learned yet goes with these cues.
    NOTHING_YET = 2
    #: There is no learned state for the key yet.
    ABSENT = 3
    #: The learned part of the recall did not complete; the result holds what the cues found.
    FAILED = 4

    def __str__(self) -> str:
        return self.name.lower().replace("_", "-")


@dataclass(frozen=True, slots=True)
class RecallLearning:
    """What a Recall reports about learning. Only APPLIED means learned results were returned."""

    outcome: LearningOutcome = LearningOutcome.ABSENT
    #: The number of carried cues the recall counted.
    carried: int = 0
    #: The number of returned hits whose atom was upserted ``generated``.
    generated: int = 0
    #: Reference and carried cues naming a reference with a generated atom.
    generated_cues: int = 0
    #: True when the recall stopped at a work bound, so learned results may be incomplete.
    capped: bool = False


@dataclass(slots=True)
class RecallResult:
    """The complete Recall output."""

    hits: list[RecallHit] = field(default_factory=list)
    #: The episode the recall added its hits to: the request's, the server-minted one with
    #: ``new_episode``, else EPISODE_NONE.
    episode_id: int = EPISODE_NONE
    learning: RecallLearning = field(default_factory=RecallLearning)


def decode_recall_hit(p: bytes) -> RecallHit:
    """A Recall Result frame: {8 reserved}{u8 flags}{u8 cues}{u16 len, type}{u16 len, id}{10 reserved}."""
    c = Cursor(p)
    c.skip(_RECALL_HIT_HEAD)
    hit = c.u8()
    cues = c.u8()
    ref_type, ref_id = c.ref()
    c.skip(_RECALL_HIT_TAIL)
    if not c.ok:
        raise ProtocolError("arbor: truncated recall result frame")
    if c.remaining():
        raise ProtocolError(f"arbor: recall result frame has {c.remaining()} trailing bytes")
    return RecallHit(
        ref_type=ref_type,
        ref_id=ref_id,
        learned=hit & _HIT_LEARNED != 0,
        related=hit & _HIT_RELATED != 0,
        generated=hit & _HIT_GENERATED != 0,
        fired=hit & HIT_FIRED != 0,
        cues=cues,
    )


def decode_recall_end(p: bytes, res: RecallResult) -> None:
    """{u64 episode_id}{u8 outcome}{11 reserved}{u8 capped}{u8 carried}{u8 generated}
    {u8 generated_cues}{2 reserved}."""
    if len(p) != _RECALL_END_LEN:
        raise ProtocolError(f"arbor: recall ResultEnd payload of {len(p)} bytes (want {_RECALL_END_LEN})")
    try:
        outcome = LearningOutcome(p[8])
    except ValueError:
        raise ProtocolError(f"arbor: recall ResultEnd has unknown learning outcome {p[8]}") from None
    res.episode_id = u64_at(p, 0)
    res.learning = RecallLearning(
        outcome=outcome, capped=p[20] != 0, carried=p[21], generated=p[22], generated_cues=p[23]
    )
