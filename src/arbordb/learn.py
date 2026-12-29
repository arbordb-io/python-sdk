"""Learn and episodes: teaching the engine what was actually used, and how it went."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from .errors import InvalidRequestError, NoEpisodeError, ProtocolError
from .ref import Ref
from .wire import EPISODE_NONE, OP_EPISODE, OP_LEARN, Frame, check_uint, f32_round, put_f32, put_ref, put_u64, u64_at

__all__ = ["MAX_DREW_ON", "MAX_OBSERVED", "LearnReport", "LearnRequest"]

#: The most references one Learn may name in ``drew_on``.
MAX_DREW_ON = 16

#: The most references one Learn may name in ``observed``.
MAX_OBSERVED = 16

_LF_ACTED = 0x01
_LF_REWARD = 0x02
_LF_CLOSE = 0x04
_LF_DREW = 0x08
_LF_OBSERVED = 0x10
_LF_SCOPED = 0x20

_LEARN_ACK_LEN = 4
_EPISODE_ACK_LEN = 8


@dataclass
class LearnRequest:
    """Teaches through one episode, opened by a Search, Recall, Upsert or ``open_episode``.

    Set any of ``acted``, ``reward``, ``drew_on``, ``observed`` and ``close``; they travel together
    as one Learn op and are applied together. An episode the engine never knew (ServerError
    "unknown episode"), a closed one ("episode closed"), or a ``drew_on`` or ``observed`` reference
    not stored under the episode's key is a ServerError, and nothing is applied.
    """

    #: The episode to teach on. EPISODE_NONE is refused (NoEpisodeError).
    episode: int = EPISODE_NONE
    #: The caller engaged with the episode's results: a weaker signal than ``reward``.
    acted: bool = False
    #: The instructive signal, in [-1, 1]; None sends none. Outside that range (or NaN) is
    #: refused, never clamped.
    reward: float | None = None
    #: The 1..MAX_DREW_ON references the caller actually used in forming its response, not
    #: everything the read returned. Each must be stored under the episode's isolation key. A
    #: reference the episode never fired is added to it as drawn on. The engine keeps these as a
    #: set per episode: naming one again is accepted and adds nothing. None sends none.
    drew_on: Sequence[Ref] | None = None
    #: 1..MAX_OBSERVED references that happened together, whether or not any read returned them: who
    #: attended with what, which parts were fitted in one job. Use ``drew_on`` instead for results
    #: the caller used in forming its response. Each must be stored under the episode's isolation
    #: key. It cannot be combined with ``drew_on`` or ``acted``. None sends none.
    observed: Sequence[Ref] | None = field(default=None, kw_only=True)
    #: Binds ``reward`` to the ``drew_on`` references rather than to the episode as a whole. Needs
    #: ``reward`` and a non-empty ``drew_on``.
    scoped_reward: bool = False
    #: Ends the episode now and hands it to the learner. A byte-identical retry of the Learn that
    #: closed a recently closed episode gets that Learn's report again and applies nothing, so a
    #: lost reply is safe to retry.
    close: bool = False

    def encode(self) -> bytes:
        """{u8 flags}[f32 reward][u8 n, n x {u16 len, type, u16 len, id}]."""
        check_uint("episode", self.episode, 64)
        if self.episode == EPISODE_NONE:
            raise NoEpisodeError()
        if (
            not self.acted
            and self.reward is None
            and not self.close
            and self.drew_on is None
            and self.observed is None
        ):
            raise InvalidRequestError("arbor: a learn request sets acted, reward, drew_on, observed or close")
        if self.observed is not None and (self.drew_on is not None or self.acted):
            raise InvalidRequestError("arbor: observed cannot be combined with drew_on or acted")
        if self.scoped_reward and self.reward is None:
            raise InvalidRequestError("arbor: scoped_reward requires reward")
        if self.scoped_reward and not self.drew_on:
            raise InvalidRequestError("arbor: scoped_reward requires a non-empty drew_on")
        flags = 0
        if self.acted:
            flags |= _LF_ACTED
        if self.close:
            flags |= _LF_CLOSE
        if self.scoped_reward:
            flags |= _LF_SCOPED
        reward = None
        if self.reward is not None:
            try:
                reward = f32_round(float(self.reward))
            except (OverflowError, TypeError, ValueError):
                reward = math.nan
            if not -1.0 <= reward <= 1.0:
                raise InvalidRequestError(f"arbor: a learn reward must be in [-1, 1], got {self.reward!r}")
            flags |= _LF_REWARD
        given, name, most, bit = self.drew_on, "drew_on", MAX_DREW_ON, _LF_DREW
        if self.observed is not None:
            given, name, most, bit = self.observed, "observed", MAX_OBSERVED, _LF_OBSERVED
        refs = None
        if given is not None:
            refs = list(given)
            if not 1 <= len(refs) <= most:
                raise InvalidRequestError(f"arbor: {name} names 1..{most} references, got {len(refs)}")
            for i, d in enumerate(refs):
                if not isinstance(d, Ref):
                    raise InvalidRequestError(f"arbor: {name} reference {i} is not a Ref")
                d.check(f"{name} reference {i}")
            flags |= bit
        b = bytearray([flags])
        if reward is not None:
            put_f32(b, reward)
        if refs is not None:
            b.append(len(refs))
            for d in refs:
                put_ref(b, d.ref_type, d.ref_id)
        return bytes(b)

    def frame(self) -> Frame:
        return Frame(op=OP_LEARN, episode_id=self.episode, payload=self.encode())


def record_request(refs: Sequence[Ref]) -> LearnRequest:
    """The Learn that ``record`` sends, checked before an episode is opened for it."""
    req = LearnRequest(episode=1, observed=list(refs), close=True)
    req.encode()
    return req


@dataclass(frozen=True, slots=True)
class LearnReport:
    """What a Learn reports about the episode."""

    #: The number of ``drew_on`` or ``observed`` references this Learn named.
    drew_on: int = 0
    #: Those naming a generated atom.
    drew_on_generated: int = 0
    #: Atoms in the episode after this Learn applied (the closed trace when ``close`` is set).
    #: ``observed`` references are not counted here.
    trace: int = 0
    #: Those upserted generated.
    trace_generated: int = 0


def decode_learn_ack(p: bytes) -> LearnReport:
    if len(p) != _LEARN_ACK_LEN:
        raise ProtocolError(f"arbor: learn Ack payload of {len(p)} bytes (want {_LEARN_ACK_LEN})")
    return LearnReport(drew_on=p[0], drew_on_generated=p[1], trace=p[2], trace_generated=p[3])


def episode_frame(isolation_key: int, episode: int) -> Frame:
    """The Episode op: {u64 isolation key}, the header carrying the caller's id or 0 to mint one."""
    check_uint("isolation_key", isolation_key, 64)
    check_uint("episode", episode, 64)
    b = bytearray()
    put_u64(b, isolation_key)
    return Frame(op=OP_EPISODE, episode_id=episode, payload=bytes(b))


def decode_episode_ack(p: bytes, asked: int) -> int:
    if len(p) != _EPISODE_ACK_LEN:
        raise ProtocolError(f"arbor: episode ack of {len(p)} bytes (want {_EPISODE_ACK_LEN})")
    got = u64_at(p, 0)
    if got == EPISODE_NONE or (asked != EPISODE_NONE and got != asked):
        raise ProtocolError(f"arbor: server opened episode {got} for a request for {asked}")
    return got
