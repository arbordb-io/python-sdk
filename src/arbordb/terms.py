"""Term ids, the server's tokenizer, isolation keys and episode ids."""

from __future__ import annotations

import re
import secrets
import uuid
from collections.abc import Iterable
from typing import NamedTuple

from .errors import InvalidRequestError

__all__ = [
    "MAX_QUERY_TERMS",
    "MAX_TYPES",
    "TOKENIZER_VERSION",
    "TokenWeight",
    "hash_isolation_key",
    "new_episode_id",
    "query_terms",
    "term_id",
    "term_ids",
    "tokenize",
]

#: The tokenizer version this SDK implements. Every client writing to one namespace must use the
#: same version: term ids only match when every client hashes identically.
TOKENIZER_VERSION = 1

#: The most term ids one Search or Recall feature cue may carry; the server rejects more.
MAX_QUERY_TERMS = 256

#: The most reference types a Search, Recall or Predict filter may name.
MAX_TYPES = 8

_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK = (1 << 64) - 1
_MAX_TERM_LEN = 64
_TOKEN = re.compile(rb"[A-Za-z0-9]+")


class TokenWeight(NamedTuple):
    """One sparse feature entry: a u64 term id and its term frequency."""

    id: int
    weight: float


def _fnv1a(data: bytes) -> int:
    h = _FNV_OFFSET
    for c in data:
        h = ((h ^ c) * _FNV_PRIME) & _MASK
    return h


def term_id(token: str | bytes) -> int:
    """Hashes one already-normalized token to its u64 term id (FNV-1a 64 over its UTF-8 bytes).

    The token is not lowercased or truncated here; ``tokenize`` does that.
    """
    return _fnv1a(token.encode("utf-8") if isinstance(token, str) else bytes(token))


def tokenize(text: str | bytes) -> list[TokenWeight]:
    """Tokenizes text exactly as the server does (TOKENIZER_VERSION 1).

    Splits on every byte that is not ASCII alphanumeric (so any non-ASCII byte separates),
    lowercases ASCII, truncates each token to 64 bytes, hashes it with ``term_id`` and counts the
    raw term frequency. Returns the run sorted ascending by id, without duplicates. No stemming,
    stopwords or Unicode folding; single-character tokens are kept.

    The result is directly usable as upsert sparse features. For a query take only the ids
    (``term_ids``, or ``query_terms``).
    """
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    tf: dict[int, float] = {}
    for tok in _TOKEN.findall(data):
        tid = _fnv1a(tok[:_MAX_TERM_LEN].lower())
        tf[tid] = tf.get(tid, 0.0) + 1.0
    return [TokenWeight(tid, w) for tid, w in sorted(tf.items())]


def term_ids(pairs: Iterable[TokenWeight]) -> list[int]:
    """The ids of a sparse feature run, in order."""
    return [p[0] for p in pairs]


def query_terms(text: str | bytes) -> list[int]:
    """Tokenizes text into a query term run: sorted ids without duplicates, no weights."""
    return term_ids(tokenize(text))


def hash_isolation_key(key: bytes | str | uuid.UUID) -> int:
    """Derives a u64 isolation key (FNV-1a 64) from bytes, a str's UTF-8, or a UUID's 16 raw bytes.

    An isolation key is a partition label, not a security boundary: derive it from server-issued
    ids (such as UUIDs), never from user-controlled strings. The server only sees the u64, so every
    client writing to a namespace must derive keys the same way. 0 means "no isolation".

    A str is hashed as its text, so ``"01a1cca4-…"`` and ``uuid.UUID("01a1cca4-…")`` give different
    keys; ARQL's ``iso uuid`` hashes the raw bytes, so pass the UUID to match it.
    """
    if isinstance(key, uuid.UUID):
        data = key.bytes
    elif isinstance(key, str):
        data = key.encode("utf-8")
    elif isinstance(key, (bytes, bytearray, memoryview)):
        data = bytes(key)
    else:
        raise InvalidRequestError(f"arbor: an isolation key derives from bytes, str or UUID, got {type(key).__name__}")
    return _fnv1a(data)


def new_episode_id() -> int:
    """A random non-zero episode id for a client-chosen episode.

    Send it on a Search, Recall or Upsert to add their results to that episode, then Learn on the
    same id. ``RecallRequest.new_episode`` has the server mint one instead.
    """
    while True:
        v = secrets.randbits(64)
        if v != 0:
            return v


def normalize_terms(ids: Iterable[int]) -> list[int]:
    """Ids sorted ascending without duplicates, as the server requires."""
    return sorted(set(ids))


def normalize_sparse(pairs: Iterable[TokenWeight | tuple[int, float]]) -> list[TokenWeight]:
    """A sparse feature run sorted by id, duplicates merged by summing their weights."""
    acc: dict[int, float] = {}
    for tid, w in pairs:
        acc[tid] = acc.get(tid, 0.0) + float(w)
    return [TokenWeight(tid, w) for tid, w in sorted(acc.items())]
