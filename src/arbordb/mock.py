"""An in-memory stand-in for ``Client`` in unit tests."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .arql import parse_arql
from .client import _uuid_id
from .errors import NoEpisodeError
from .learn import LearnReport, LearnRequest, record_request
from .predict import KeyStatus, PredictShareRequest, PredictShareResult, PredictStatus
from .recall import LearningOutcome, RecallLearning, RecallRequest, RecallResult
from .ref import Ref
from .search import SearchRequest, SearchResult
from .terms import TokenWeight, new_episode_id
from .wire import DEFAULT_REF_TYPE, EPISODE_NONE
from .write import DeleteRequest, UpsertRequest, UpsertResult

__all__ = ["MockClient"]

_OPS = (
    "ping",
    "flush",
    "upsert",
    "upsert_atom",
    "delete",
    "delete_ref",
    "search",
    "recall",
    "learn",
    "open_episode",
    "open_episode_id",
    "record",
    "predict_share",
    "observe_status",
    "arql",
    "close",
)


class MockClient:
    """Implements ``ArborClient`` without a server.

    Pass a handler per operation you care about, keyed by method name; it is called with the
    method's arguments (without ``timeout``) and its return value or exception is the operation's.
    An operation without a handler validates its request as the client does and returns an empty
    result. Every call is recorded in ``calls`` as ``(name, args)``.

    Example::

        mock = MockClient(search=lambda req: SearchResult(hits=[SearchHit("doc", b"d-1", 1.0)]))
    """

    def __init__(self, **handlers: Callable[..., Any]) -> None:
        unknown = set(handlers) - set(_OPS)
        if unknown:
            raise TypeError(f"MockClient: unknown operations {sorted(unknown)}")
        self.handlers: dict[str, Callable[..., Any]] = dict(handlers)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.closed = False

    def _call(self, name: str, *args: Any) -> tuple[bool, Any]:
        self.calls.append((name, args))
        h = self.handlers.get(name)
        if h is None:
            return False, None
        return True, h(*args)

    def __enter__(self) -> MockClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ping(self, *, timeout: float | None = None) -> None:
        self._call("ping")

    def flush(self, *, timeout: float | None = None) -> None:
        self._call("flush")

    def upsert(
        self,
        id: bytes | uuid.UUID,
        dense: Sequence[float] = (),
        sparse: Sequence[TokenWeight] = (),
        isolation_key: int = 0,
        *,
        timeout: float | None = None,
    ) -> UpsertResult:
        handled, out = self._call("upsert", id, dense, sparse, isolation_key)
        if handled:
            return out
        UpsertRequest(ref_type=DEFAULT_REF_TYPE, ref_id=_uuid_id(id), dense=dense, sparse=sparse, isolation_key=isolation_key).encode()
        return UpsertResult()

    def upsert_atom(self, req: UpsertRequest, *, timeout: float | None = None) -> UpsertResult:
        """Without a handler it reports ``fired`` when ``req.episode`` is set: a mock has no
        episode limit to keep the atom out."""
        handled, out = self._call("upsert_atom", req)
        if handled:
            return out
        req.encode()
        return UpsertResult(fired=req.episode != EPISODE_NONE)

    def delete(self, id: bytes | uuid.UUID, *, isolation_key: int = 0, timeout: float | None = None) -> None:
        handled, _ = self._call("delete", id, isolation_key)
        if not handled:
            DeleteRequest(DEFAULT_REF_TYPE, _uuid_id(id), isolation_key).encode()

    def delete_ref(
        self,
        ref_type: str,
        ref_id: bytes | str | uuid.UUID,
        *,
        isolation_key: int = 0,
        timeout: float | None = None,
    ) -> None:
        handled, _ = self._call("delete_ref", ref_type, ref_id, isolation_key)
        if not handled:
            DeleteRequest(ref_type, ref_id, isolation_key).encode()

    def search(self, req: SearchRequest, *, timeout: float | None = None) -> SearchResult:
        handled, out = self._call("search", req)
        if handled:
            return out
        req.validate()
        return SearchResult(episode_id=req.episode)

    def recall(self, req: RecallRequest, *, timeout: float | None = None) -> RecallResult:
        """Without a handler it validates the request, mints an episode for ``new_episode``, and
        reports ABSENT: a mock has no learned state."""
        handled, out = self._call("recall", req)
        if handled:
            return out
        req.validate()
        ep = new_episode_id() if req.new_episode else req.episode
        return RecallResult(episode_id=ep, learning=RecallLearning(outcome=LearningOutcome.ABSENT))

    def learn(self, req: LearnRequest, *, timeout: float | None = None) -> LearnReport:
        """Without a handler it validates the request as the client does; it cannot know which
        references an episode holds or whether it is closed."""
        handled, out = self._call("learn", req)
        if handled:
            return out
        req.encode()
        return LearnReport()

    def open_episode(self, isolation_key: int = 0, *, timeout: float | None = None) -> int:
        handled, out = self._call("open_episode", isolation_key)
        return out if handled else new_episode_id()

    def open_episode_id(self, isolation_key: int, episode: int, *, timeout: float | None = None) -> None:
        """Without a handler it only refuses EPISODE_NONE: a mock cannot know which ids are open."""
        handled, _ = self._call("open_episode_id", isolation_key, episode)
        if not handled and episode == EPISODE_NONE:
            raise NoEpisodeError()

    def record(self, refs: Sequence[Ref], isolation_key: int = 0, *, timeout: float | None = None) -> LearnReport:
        """Without a handler it checks ``refs``, then calls ``open_episode`` and ``learn`` as the
        client does."""
        handled, out = self._call("record", refs, isolation_key)
        if handled:
            return out
        req = record_request(refs)
        req.episode = self.open_episode(isolation_key)
        return self.learn(req)

    def predict_share(self, req: PredictShareRequest, *, timeout: float | None = None) -> PredictShareResult:
        """Without a handler it validates the request and answers NO_INFORMATION."""
        handled, out = self._call("predict_share", req)
        if handled:
            return out
        req.encode()
        return PredictShareResult(status=PredictStatus.NO_INFORMATION)

    def observe_status(self, isolation_key: int = 0, *, timeout: float | None = None) -> KeyStatus:
        handled, out = self._call("observe_status", isolation_key)
        return out if handled else KeyStatus()

    def arql(
        self, query: str, bindings: Mapping[str, Any] | None = None, *, timeout: float | None = None
    ) -> SearchResult:
        """Without a handler it compiles the query (so syntax errors surface), then calls ``search``."""
        handled, out = self._call("arql", query, bindings)
        if handled:
            return out
        return self.search(parse_arql(query, bindings))

    def close(self) -> None:
        self._call("close")
        self.closed = True
