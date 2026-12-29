"""Python client for ArborDB (https://arbordb.io), a managed database that learns which results helped.

ArborDB stores references to your own things (a type and an id) with their features, and:

- ``search`` finds references by likeness: keyword, vector, or both combined.
- ``recall`` returns references related to all of your cues together, in context, based on what
  the engine has learned from use.
- ``learn`` teaches the engine, through episodes, which results were actually useful.
- ``predict_share`` estimates which references are likely to come next given cue references.

A client connects to one namespace for its whole life; requests carry no namespace. Results are
references: fetch content from your own store. One reference (type plus id, within an optional
isolation key) is one stored item: upserting it again updates it, and deleting it removes it.

Learning is opt-in per request through an episode id: a search or recall carrying one opens it, and
returned hits may be added to it, an upsert adds the written reference, and ``learn`` teaches on the
same id. EPISODE_NONE (0) means nothing is learned.

Connections use TLS unless ``Config.plaintext`` is set. The core client uses only the standard
library.
"""

from .arql import ARQLError, Query, parse_arql, parse_query, variables
from .client import ArborClient, Client, connect
from .config import Config, REDACTED_TOKEN
from .errors import (
    ArborError,
    ArborTimeoutError,
    ClientClosedError,
    ConfigError,
    ConnectError,
    ConnectionLostError,
    FrameTooLargeError,
    HandshakeError,
    InvalidRequestError,
    NoEpisodeError,
    PredictShareUnsupportedError,
    ProtocolError,
    ServerError,
)
from .learn import MAX_DREW_ON, MAX_OBSERVED, LearnReport, LearnRequest
from .mock import MockClient
from .predict import (
    MAX_PREDICT_CUES,
    MAX_PREDICT_SHARE_WORK,
    PREDICT_SHARE_VERSION,
    KeyStatus,
    PredictDirection,
    PredictShareHit,
    PredictShareRequest,
    PredictShareResult,
    PredictStatus,
)
from .recall import MAX_CARRIED, MAX_CUES, Cue, LearningOutcome, RecallHit, RecallLearning, RecallRequest, RecallResult
from .ref import Ref
from .search import SearchHit, SearchMode, SearchRequest, SearchResult
from .terms import (
    MAX_QUERY_TERMS,
    MAX_TYPES,
    TOKENIZER_VERSION,
    TokenWeight,
    hash_isolation_key,
    new_episode_id,
    query_terms,
    term_id,
    term_ids,
    tokenize,
)
from .wire import DEFAULT_REF_TYPE, EPISODE_NONE, Frame
from .write import DeleteRequest, UpsertRequest, UpsertResult

__version__ = "0.1.0"

__all__ = [
    "ARQLError",
    "ArborClient",
    "ArborError",
    "ArborTimeoutError",
    "Client",
    "ClientClosedError",
    "Config",
    "ConfigError",
    "ConnectError",
    "ConnectionLostError",
    "Cue",
    "DEFAULT_REF_TYPE",
    "DeleteRequest",
    "EPISODE_NONE",
    "Frame",
    "FrameTooLargeError",
    "HandshakeError",
    "InvalidRequestError",
    "KeyStatus",
    "LearnReport",
    "LearnRequest",
    "LearningOutcome",
    "MAX_CARRIED",
    "MAX_CUES",
    "MAX_DREW_ON",
    "MAX_OBSERVED",
    "MAX_PREDICT_CUES",
    "MAX_PREDICT_SHARE_WORK",
    "MAX_QUERY_TERMS",
    "MAX_TYPES",
    "MockClient",
    "NoEpisodeError",
    "PREDICT_SHARE_VERSION",
    "PredictDirection",
    "PredictShareHit",
    "PredictShareRequest",
    "PredictShareResult",
    "PredictShareUnsupportedError",
    "PredictStatus",
    "ProtocolError",
    "Query",
    "REDACTED_TOKEN",
    "RecallHit",
    "RecallLearning",
    "RecallRequest",
    "RecallResult",
    "Ref",
    "SearchHit",
    "SearchMode",
    "SearchRequest",
    "SearchResult",
    "ServerError",
    "TOKENIZER_VERSION",
    "TokenWeight",
    "UpsertRequest",
    "UpsertResult",
    "connect",
    "hash_isolation_key",
    "new_episode_id",
    "parse_arql",
    "parse_query",
    "query_terms",
    "term_id",
    "term_ids",
    "tokenize",
    "variables",
]
