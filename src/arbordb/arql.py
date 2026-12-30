"""ARQL: a small text query language compiled, client-side, into Search, Recall and Predict requests.

search (``find`` is the same verb)::

    mode sparse|dense|hybrid|auto   keyword / vector / both (default auto; 'learned' is an error: use recall)
    text "<words>" | $str           tokenized into term ids
    sparse <ids> | $var             term ids: literal "1,2,3", a list of ints, or a str to tokenize
    dense $var                      a sequence of floats ($vec / $vec(N) unbound = a unit vector)
    iso <u64> | $var                isolation key: a u64, or a $var bound to an int (used as is)
    iso uuid "<uuid>" | $var        isolation key hash_isolation_key(the UUID's 16 raw bytes)
    top <n> | limit <n>             result limit (0 = server default 20)
    types a,b | $var                reference-type filter (at most 8)
    episode <u64> | $var            join that episode: add the returned hits to it
    episode new                     open a fresh episode (new_episode_id)

recall::

    cue "<words>" | $str            a feature cue from text
    cue sparse <ids> | $var         a feature cue from term ids
    cue dense $var                  a feature cue with an embedding (variables only)
    cue ref <type> "<id>"           a reference cue; a canonical UUID id becomes its 16 raw bytes
    iso, top/limit, types           as in search
    episode <u64> | $var | new      join that episode, or have the server mint one

predict::

    cue ref <type> "<id>" ...       1..8 reference cues (no text, sparse or dense cues)
    iso, types                      as in recall
    budget <n> | $var               the work budget (optional)
    min_generation <u64> | $var     answer STALE instead of reading older learned state

A query never names a namespace: it runs in the connection's. ``#`` starts a comment to the end of
the line. A quoted word is never a keyword.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import InvalidRequestError
from .predict import MAX_PREDICT_CUES, MAX_PREDICT_SHARE_WORK, PredictShareRequest
from .recall import MAX_CUES, Cue, RecallRequest
from .ref import Ref
from .search import SearchMode, SearchRequest
from .terms import MAX_TYPES, TokenWeight, hash_isolation_key, new_episode_id, query_terms
from .wire import U16_MAX, U64_MAX

__all__ = [
    "ARQLError",
    "CUE_KIND_DENSE",
    "CUE_KIND_REF",
    "CUE_KIND_SPARSE",
    "CUE_KIND_TEXT",
    "VERB_PREDICT",
    "VERB_RECALL",
    "VERB_SEARCH",
    "Query",
    "parse_arql",
    "parse_query",
    "variables",
]

VERB_SEARCH = "search"
VERB_RECALL = "recall"
VERB_PREDICT = "predict"

CUE_KIND_TEXT = "text"
CUE_KIND_SPARSE = "sparse"
CUE_KIND_DENSE = "dense"
CUE_KIND_REF = "ref"

_KW_CUE = "cue"
_KW_TEXT = "text"
_KW_SPARSE = "sparse"
_KW_DENSE = "dense"
_KW_REF = "ref"
_KW_MODE = "mode"
_KW_ISO = "iso"
_KW_UUID = "uuid"
_KW_TOP = "top"
_KW_LIMIT = "limit"
_KW_TYPES = "types"
_KW_EPISODE = "episode"
_KW_NEW = "new"
_KW_LEARN = "learn"
_KW_BUDGET = "budget"
_KW_MIN_GENERATION = "min_generation"

_CLAUSE_KEYWORDS = frozenset(
    {_KW_CUE, _KW_TEXT, _KW_MODE, _KW_ISO, _KW_TOP, _KW_LIMIT, _KW_TYPES, _KW_EPISODE, _KW_LEARN}
)
_UNSUPPORTED = {
    "expand": "Search has no expansion (use Recall)",
    "hops": "Search has no expansion (use Recall)",
    "hop_min": "Search has no expansion (use Recall)",
}
_CUE_EXAMPLES = 'e.g. cue "words", cue sparse 1,2, cue dense $v or cue ref ticket "<id>"'
_PREDICT_CUE_USAGE = 'cue ref <type> "<id>"'
_DEFAULT_VEC_DIMS = 1536


class ARQLError(InvalidRequestError):
    """An ARQL query that does not compile."""


@dataclass
class Query:
    """A parsed ARQL query. Exactly one of ``search``, ``recall`` or ``predict_share`` is set, and
    ``verb`` names it. For a recall or predict, ``cue_kinds[c]`` is the CUE_KIND_* of cue c."""

    verb: str
    search: SearchRequest | None = None
    recall: RecallRequest | None = None
    predict_share: PredictShareRequest | None = None
    cue_kinds: list[str] = field(default_factory=list)


def _scan(q: str) -> tuple[list[str], list[bool]]:
    """Splits q into tokens, skipping # comments and honouring "quoted" strings."""
    tokens: list[str] = []
    quoted: list[bool] = []
    in_quotes = in_comment = False
    start = -1

    def emit(end: int, q_: bool) -> None:
        nonlocal start
        tokens.append(q[start:end])
        quoted.append(q_)
        start = -1

    for i, ch in enumerate(q):
        if in_comment:
            if ch == "\n":
                in_comment = False
            continue
        if ch == "#" and not in_quotes:
            if start != -1:
                emit(i, False)
            in_comment = True
            continue
        if ch == '"':
            if in_quotes:
                emit(i, True)
                in_quotes = False
            else:
                if start != -1:
                    emit(i, False)
                start = i + 1
                in_quotes = True
            continue
        if ch in " \t\r\n" and not in_quotes:
            if start != -1:
                emit(i, False)
        elif start == -1:
            start = i
    if start != -1:
        emit(len(q), False)
    return tokens, quoted


def variables(query: str) -> list[str]:
    """The ``$names`` the query references, in order, in every value position.

    Any value that starts with ``$`` is a variable (quoted or not), and some unbound ones get
    placeholders (``$vec``, ``$tokens``), so a caller that binds nothing should refuse a query
    whose ``variables`` is non-empty."""
    tokens, _ = _scan(query)
    return [t[1:] for t in tokens if len(t) > 1 and t[0] == "$"]


def _split_list(val: str) -> list[str]:
    return [p for p in val.replace(",", " ").split() if p]


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_u(val: str, bits: int, what: str) -> int:
    if not (val.isascii() and val.isdigit()):
        raise ARQLError(what)
    n = int(val)
    if n >> bits:
        raise ARQLError(what)
    return n


def _u64_of(name: str, v: object) -> int:
    if _is_int(v):
        if v < 0:
            raise ARQLError(f"'{name}' must be non-negative")
        if v > U64_MAX:
            raise ARQLError(f"'{name}' exceeds the u64 range")
        return v
    if isinstance(v, str):
        return _parse_u(v, 64, f"invalid '{name}': {v!r} is not a u64")
    raise ARQLError(f"invalid type for '{name}': {type(v).__name__}")


def _lookup(vars: Mapping[str, Any], val: str) -> tuple[Any, str, bool]:
    """(value, name, is_var) for a $variable; raises when it is not bound."""
    if not val.startswith("$"):
        return None, "", False
    name = val[1:]
    if name not in vars:
        raise ARQLError(f"variable '{name}' not bound")
    return vars[name], name, True


def _reject_keyword(key: str, verb: str) -> None:
    if key in _UNSUPPORTED:
        raise ARQLError(f"ARQL keyword '{key}' is not supported: {_UNSUPPORTED[key]}")
    if key == _KW_LEARN:
        raise ARQLError("use `episode new` to open an episode")
    if key == _KW_CUE and verb == VERB_SEARCH:
        raise ARQLError("cue is a recall keyword; a search takes text, sparse and dense")
    if verb == VERB_PREDICT and key in (_KW_TEXT, _KW_SPARSE, _KW_DENSE):
        raise ARQLError('a predict takes references only: write cue ref <type> "<id>"')
    if verb != VERB_PREDICT and key in (_KW_BUDGET, _KW_MIN_GENERATION):
        raise ARQLError(f"ARQL keyword '{key}' belongs to predict")
    if verb == VERB_RECALL and key in (_KW_TEXT, _KW_SPARSE, _KW_DENSE):
        raise ARQLError(
            "in recall, write each cue as `cue ...` (e.g. cue \"words\", cue sparse 1,2, cue dense $v)"
        )


def _is_clause_keyword(tok: str, quoted: bool) -> bool:
    return not quoted and tok.lower() in _CLAUSE_KEYWORDS


def _is_predict_keyword(tok: str, quoted: bool) -> bool:
    if quoted:
        return False
    return tok.lower() in (_KW_BUDGET, _KW_MIN_GENERATION) or _is_clause_keyword(tok, quoted)


def _text_terms(vars: Mapping[str, Any], val: str) -> list[int]:
    v, name, is_var = _lookup(vars, val)
    if is_var:
        if not isinstance(v, str):
            raise ARQLError(f"invalid type for text variable '{name}': expected str")
        val = v
    return query_terms(val)


def _sparse_terms(vars: Mapping[str, Any], val: str, placeholder: bool) -> list[int]:
    if not val.startswith("$"):
        ids = []
        for part in _split_list(val):
            if ":" in part:
                raise ARQLError(
                    f"invalid sparse terms: term '{part}' has a weight; Search term ids carry no weights "
                    "(use 'text' or bare ids)"
                )
            ids.append(_parse_u(part, 64, f"invalid sparse terms: invalid term id '{part}'"))
        return ids
    name = val[1:]
    if name not in vars:
        if placeholder and name == "tokens":
            return [1, 2]
        raise ARQLError(f"variable '{name}' not bound")
    v = vars[name]
    if isinstance(v, str):
        return query_terms(v)
    if isinstance(v, Sequence) and not isinstance(v, (bytes, bytearray)):
        if v and isinstance(v[0], TokenWeight):
            raise ARQLError(
                f"sparse variable '{name}' holds TokenWeights; term ids carry no weights (bind term_ids(pairs))"
            )
        if all(_is_int(x) for x in v):
            return list(v)
    raise ARQLError(f"invalid type for sparse variable '{name}': expected a list of ints or a str")


def _unit_vector(dims: int) -> list[float]:
    return [1.0 / math.sqrt(dims)] * dims


def _dense_value(vars: Mapping[str, Any], val: str) -> list[float]:
    if not val.startswith("$"):
        raise ARQLError(f"dense query requires variable reference starting with $, got: {val}")
    name = val[1:]
    if name in vars:
        v = vars[name]
        if isinstance(v, (str, bytes, bytearray)) or not isinstance(v, Sequence):
            try:
                v = list(v)  # array('f') and other iterables of numbers
            except TypeError:
                raise ARQLError(f"invalid type for dense variable '{name}': expected a sequence of floats") from None
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            raise ARQLError(f"invalid type for dense variable '{name}': expected a sequence of floats")
        return [float(x) for x in v]
    if name == "vec":
        return _unit_vector(_DEFAULT_VEC_DIMS)
    if name.startswith("vec(") and name.endswith(")"):
        inner = name[4:-1]
        if not (inner.isascii() and inner.isdigit()) or not 0 < int(inner) <= U16_MAX:
            raise ARQLError(f"invalid vector size: {inner}")
        return _unit_vector(int(inner))
    raise ARQLError(f"variable '{name}' not bound")


def _top_value(val: str) -> int:
    return _parse_u(val, 32, f"invalid top count: {val}")


def _types_value(vars: Mapping[str, Any], val: str) -> list[str]:
    v, name, is_var = _lookup(vars, val)
    if is_var:
        if isinstance(v, str):
            types = _split_list(v)
        elif isinstance(v, Sequence) and all(isinstance(t, str) for t in v):
            types = list(v)
        else:
            raise ARQLError(f"invalid type for types variable '{name}': expected a list of str or a str")
    else:
        types = _split_list(val)
    if not 1 <= len(types) <= MAX_TYPES:
        raise ARQLError(f"types names 1..{MAX_TYPES} reference types, got {len(types)}")
    return types


def _parse_uuid(s: str) -> bytes | None:
    """The 16 raw bytes of the canonical 8-4-4-4-12 hex form (either case); nothing looser."""
    if len(s) != 36 or s[8] != "-" or s[13] != "-" or s[18] != "-" or s[23] != "-":
        return None
    hexs = s.replace("-", "")
    if len(hexs) != 32 or any(c not in "0123456789abcdefABCDEF" for c in hexs):
        return None
    return bytes.fromhex(hexs)


def _iso_clause(vars: Mapping[str, Any], tokens: list[str], i: int) -> tuple[int, int]:
    if i + 1 >= len(tokens):
        raise ARQLError("missing value for keyword 'iso'")
    val = tokens[i + 1]
    if val.lower() == _KW_UUID:
        if i + 2 >= len(tokens):
            raise ARQLError('iso uuid needs a UUID, e.g. iso uuid "01a1cca4-0556-721b-b660-b54c2db47862"')
        return _iso_uuid(vars, tokens[i + 2]), 3
    v, name, is_var = _lookup(vars, val)
    if is_var:
        if not _is_int(v) or not 0 <= v <= U64_MAX:
            raise ARQLError(
                f"iso variable '{name}' is {type(v).__name__}: iso takes a u64; bind an int, "
                f"or write iso uuid ${name} for a UUID string"
            )
        return v, 2
    return _parse_u(val, 64, f'iso takes a u64; use iso uuid "..." to hash a UUID (got {val!r})'), 2


def _iso_uuid(vars: Mapping[str, Any], val: str) -> int:
    v, name, is_var = _lookup(vars, val)
    if is_var:
        if isinstance(v, uuid.UUID):
            return hash_isolation_key(v.bytes)
        if not isinstance(v, str):
            raise ARQLError(f"invalid type for iso uuid variable '{name}': expected a UUID string")
        val = v
    raw = _parse_uuid(val)
    if raw is None:
        raise ARQLError(f"iso uuid needs a canonical UUID (8-4-4-4-12 hex), got {val!r}")
    return hash_isolation_key(raw)


def _episode_value(vars: Mapping[str, Any], val: str) -> tuple[int, bool]:
    v, name, is_var = _lookup(vars, val)
    if is_var:
        try:
            return _u64_of(name, v), False
        except ARQLError as e:
            raise ARQLError(f"invalid episode: {e}") from None
    if val.lower() == _KW_NEW:
        return 0, True
    return _parse_u(val, 64, f"invalid episode {val!r}: want a u64, a $var, or `new`"), False


def _u64_value(vars: Mapping[str, Any], name: str, val: str) -> int:
    v, vn, is_var = _lookup(vars, val)
    if is_var:
        try:
            return _u64_of(vn, v)
        except ARQLError as e:
            raise ARQLError(f"invalid {name}: {e}") from None
    return _parse_u(val, 64, f"invalid {name} {val!r}: want a u64 or a $var")


def _ref_id_bytes(s: str) -> bytes:
    raw = _parse_uuid(s)
    return raw if raw is not None else s.encode("utf-8")


def _cue_ref(vars: Mapping[str, Any], type_val: str, id_val: str) -> Ref:
    t = type_val
    v, name, is_var = _lookup(vars, type_val)
    if is_var:
        if not isinstance(v, str):
            raise ARQLError(f"invalid type for cue ref type variable '{name}': expected str")
        t = v
    if not t:
        raise ARQLError("cue ref needs a non-empty type")
    v, name, is_var = _lookup(vars, id_val)
    if not is_var:
        rid = _ref_id_bytes(id_val)
    elif isinstance(v, str):
        rid = _ref_id_bytes(v)
    elif isinstance(v, (bytes, bytearray)):
        rid = bytes(v)
    elif isinstance(v, uuid.UUID):
        rid = v.bytes
    else:
        raise ARQLError(f"invalid type for cue ref id variable '{name}': expected str, bytes or UUID")
    return Ref(t, rid)


def _bindings(bindings: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return {} if bindings is None else bindings


def _wrap(fn):  # re-raise request validation as ARQLError, keeping the message
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except ARQLError:
            raise
        except InvalidRequestError as e:
            raise ARQLError(str(e)) from None

    inner.__doc__ = fn.__doc__
    inner.__name__ = fn.__name__
    inner.__qualname__ = fn.__qualname__
    return inner


@_wrap
def parse_arql(query: str, bindings: Mapping[str, Any] | None = None) -> SearchRequest:
    """Compiles a ``search`` / ``find`` query into a SearchRequest (see the module docstring).

    ``iso`` takes a u64 and nothing else: a bare word and a $var bound to a str or bytes are
    errors, so a key is never hashed by accident; hash a UUID with ``iso uuid``. ``cue`` is a recall
    keyword and an error here; a ``recall`` or ``predict`` query is an error too: use
    ``parse_query``.

    Example::

        search iso 9919311041335180979 text "refund policy" types ticket,faq top 16
    """
    vars = _bindings(bindings)
    tokens, _ = _scan(query)
    if not tokens:
        raise ARQLError("empty query")
    verb = tokens[0].lower()
    if verb == VERB_RECALL:
        raise ARQLError("'recall' is not a Search: parse it with parse_query")
    if verb == VERB_PREDICT:
        raise ARQLError("'predict' is not a Search: parse it with parse_query")
    if verb not in (VERB_SEARCH, "find"):
        raise ARQLError("query must start with 'search' or 'find'")
    req = SearchRequest(terms=[], mode=SearchMode.AUTO)
    terms: list[int] = []
    new_episode = False
    i = 1
    while i < len(tokens):
        key = tokens[i].lower()
        _reject_keyword(key, VERB_SEARCH)
        if key == _KW_ISO:
            req.isolation_key, n = _iso_clause(vars, tokens, i)
            i += n
            continue
        if i + 1 >= len(tokens):
            raise ARQLError(f"missing value for keyword '{key}'")
        val = tokens[i + 1]
        i += 2
        if key == _KW_MODE:
            m = val.lower()
            if m == "learned":
                raise ARQLError("mode learned is not a Search mode: learned ranking is recall (Client.recall)")
            modes = {"sparse": SearchMode.SPARSE, "dense": SearchMode.DENSE, "hybrid": SearchMode.HYBRID, "auto": SearchMode.AUTO}
            if m not in modes:
                raise ARQLError(f"unknown mode '{val}'")
            req.mode = modes[m]
        elif key == _KW_TEXT:
            terms += _text_terms(vars, val)
        elif key == _KW_SPARSE:
            terms += _sparse_terms(vars, val, True)
        elif key == _KW_DENSE:
            req.embedding = _dense_value(vars, val)
        elif key in (_KW_TOP, _KW_LIMIT):
            req.limit = _top_value(val)
        elif key == _KW_TYPES:
            req.types = _types_value(vars, val)
        elif key == _KW_EPISODE:
            req.episode, new_episode = _episode_value(vars, val)
        else:
            raise ARQLError(f"unknown ARQL keyword: {key}")
    req.terms = terms
    if new_episode:
        req.episode = new_episode_id()
    has_dense, has_terms = bool(req.embedding), bool(terms)
    if req.mode is SearchMode.DENSE and not has_dense:
        raise ARQLError("mode dense requires a 'dense' clause")
    if req.mode is SearchMode.SPARSE and not has_terms:
        raise ARQLError("mode sparse requires a 'sparse' or 'text' clause")
    if req.mode is SearchMode.HYBRID and not (has_dense and has_terms):
        raise ARQLError("mode hybrid requires both 'dense' and 'sparse'/'text' clauses")
    req.validate()
    return req


@_wrap
def parse_query(query: str, bindings: Mapping[str, Any] | None = None) -> Query:
    """Compiles an ARQL query of any verb: ``search`` / ``find``, ``recall`` or ``predict``.

    A cue's position is its index: cue 0, 1, ... are bits 0, 1, ... of ``RecallHit.cues``. A bare
    word after ``cue`` is text; to cue on a word that is also a keyword (``cue "limit"``), quote it.

    Examples::

        recall iso 9919311041335180979 types ticket,doc cue "refund" cue "failed charge" cue ref customer "c-77" limit 16
        predict iso 9919311041335180979 cue ref event "e-9" cue ref ticket "t-1001" types ticket,product budget 4096
    """
    tokens, quoted = _scan(query)
    if tokens and tokens[0].lower() == VERB_RECALL:
        req, kinds = _parse_recall(tokens, quoted, _bindings(bindings))
        return Query(verb=VERB_RECALL, recall=req, cue_kinds=kinds)
    if tokens and tokens[0].lower() == VERB_PREDICT:
        return _parse_predict(tokens, quoted, _bindings(bindings))
    return Query(verb=VERB_SEARCH, search=parse_arql(query, bindings))


def _parse_recall(tokens: list[str], quoted: list[bool], vars: Mapping[str, Any]) -> tuple[RecallRequest, list[str]]:
    req = RecallRequest(cues=[])
    cues: list[Cue] = []
    kinds: list[str] = []
    i = 1
    while i < len(tokens):
        key = tokens[i].lower()
        _reject_keyword(key, VERB_RECALL)
        if key == _KW_CUE:
            cue, kind, n = _cue_clause(vars, tokens, quoted, i)
            cues.append(cue)
            kinds.append(kind)
            i += n
            continue
        if key == _KW_ISO:
            req.isolation_key, n = _iso_clause(vars, tokens, i)
            i += n
            continue
        if i + 1 >= len(tokens):
            raise ARQLError(f"missing value for keyword '{key}'")
        val = tokens[i + 1]
        i += 2
        if key == _KW_MODE:
            raise ARQLError("'mode' is not a Recall parameter")
        elif key in (_KW_TOP, _KW_LIMIT):
            req.limit = _top_value(val)
        elif key == _KW_TYPES:
            req.types = _types_value(vars, val)
        elif key == _KW_EPISODE:
            req.episode, req.new_episode = _episode_value(vars, val)
        else:
            raise ARQLError(f"unknown ARQL keyword: {key}")
    if not cues:
        raise ARQLError(f"recall needs at least one cue, {_CUE_EXAMPLES}")
    if len(cues) > MAX_CUES:
        raise ARQLError(f"recall carries at most {MAX_CUES} cues, got {len(cues)}")
    req.cues = cues
    req.validate()
    return req, kinds


def _cue_clause(vars: Mapping[str, Any], tokens: list[str], quoted: list[bool], i: int) -> tuple[Cue, str, int]:
    if i + 1 >= len(tokens) or _is_clause_keyword(tokens[i + 1], quoted[i + 1]):
        raise ARQLError(f"cue needs something to cue on, {_CUE_EXAMPLES}")
    val = tokens[i + 1]
    if not quoted[i + 1]:
        low = val.lower()
        if low == _KW_SPARSE:
            if i + 2 >= len(tokens) or _is_clause_keyword(tokens[i + 2], quoted[i + 2]):
                raise ARQLError("cue sparse needs term ids, e.g. cue sparse 1,2,3")
            return Cue(terms=_sparse_terms(vars, tokens[i + 2], False)), CUE_KIND_SPARSE, 3
        if low == _KW_DENSE:
            if i + 2 >= len(tokens) or _is_clause_keyword(tokens[i + 2], quoted[i + 2]):
                raise ARQLError("cue dense needs a variable, e.g. cue dense $v")
            return Cue(embedding=_dense_value(vars, tokens[i + 2])), CUE_KIND_DENSE, 3
        if low == _KW_REF:
            if (
                i + 3 >= len(tokens)
                or _is_clause_keyword(tokens[i + 2], quoted[i + 2])
                or _is_clause_keyword(tokens[i + 3], quoted[i + 3])
            ):
                raise ARQLError(
                    'cue ref needs a type and an id, e.g. cue ref ticket "01a1cca4-0556-721b-b660-b54c2db47862"'
                )
            return Cue(ref=_cue_ref(vars, tokens[i + 2], tokens[i + 3])), CUE_KIND_REF, 4
    return Cue(terms=_text_terms(vars, val)), CUE_KIND_TEXT, 2


def _parse_predict(tokens: list[str], quoted: list[bool], vars: Mapping[str, Any]) -> Query:
    cues: list[Ref] = []
    iso = min_gen = budget = 0
    types: list[str] = []
    i = 1
    while i < len(tokens):
        key = tokens[i].lower()
        _reject_keyword(key, VERB_PREDICT)
        if key == _KW_CUE:
            cues.append(_predict_cue(vars, tokens, quoted, i))
            i += 4
            continue
        if key == _KW_ISO:
            iso, n = _iso_clause(vars, tokens, i)
            i += n
            continue
        if key == _KW_MODE:
            raise ARQLError("'mode' is not a Predict parameter")
        if key == _KW_EPISODE:
            raise ARQLError("'episode' is not a Predict parameter: a predict is a pure read")
        if key in (_KW_TOP, _KW_LIMIT):
            raise ARQLError(f"'{key}' is not a Predict parameter: a predict has no limit (it returns at most 16 hits)")
        if i + 1 >= len(tokens):
            raise ARQLError(f"missing value for keyword '{key}'")
        val = tokens[i + 1]
        i += 2
        if key == _KW_TYPES:
            types = _types_value(vars, val)
        elif key == _KW_MIN_GENERATION:
            min_gen = _u64_value(vars, _KW_MIN_GENERATION, val)
        elif key == _KW_BUDGET:
            b = _u64_value(vars, _KW_BUDGET, val)
            if b > MAX_PREDICT_SHARE_WORK:
                raise ARQLError(f"budget is at most {MAX_PREDICT_SHARE_WORK}, got {b}")
            budget = b
        else:
            raise ARQLError(f"unknown ARQL keyword: {key}")
    if not cues:
        raise ARQLError('predict needs at least one cue, e.g. cue ref ticket "<id>"')
    if len(cues) > MAX_PREDICT_CUES:
        raise ARQLError(f"predict carries at most {MAX_PREDICT_CUES} cues, got {len(cues)}")
    req = PredictShareRequest(cues=cues, isolation_key=iso, types=types, min_generation=min_gen, work_budget=budget)
    req.encode()
    return Query(verb=VERB_PREDICT, predict_share=req, cue_kinds=[CUE_KIND_REF] * len(cues))


def _predict_cue(vars: Mapping[str, Any], tokens: list[str], quoted: list[bool], i: int) -> Ref:
    if i + 1 >= len(tokens) or _is_predict_keyword(tokens[i + 1], quoted[i + 1]):
        raise ARQLError(f"cue needs something to cue on: a predict takes references only, {_PREDICT_CUE_USAGE}")
    if quoted[i + 1] or tokens[i + 1].lower() != _KW_REF:
        raise ARQLError(
            f"a predict takes references only ({_PREDICT_CUE_USAGE}); text, sparse and dense cues are for recall"
        )
    if (
        i + 3 >= len(tokens)
        or _is_predict_keyword(tokens[i + 2], quoted[i + 2])
        or _is_predict_keyword(tokens[i + 3], quoted[i + 3])
    ):
        raise ARQLError(f"cue ref needs a type and an id, e.g. {_PREDICT_CUE_USAGE}")
    return _cue_ref(vars, tokens[i + 2], tokens[i + 3])
