"""References: the identity a client stores its own things under."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from .wire import U16_MAX, to_ref_id
from .errors import InvalidRequestError

__all__ = ["Ref"]


@dataclass(frozen=True, slots=True)
class Ref:
    """A reference ``{ref_type, ref_id}``, the identity a reference was upserted under.

    ``ref_id`` is bytes; a str is accepted and stored as its UTF-8 bytes, a ``uuid.UUID`` as its 16
    raw bytes.
    """

    ref_type: str
    ref_id: bytes

    def __init__(self, ref_type: str, ref_id: bytes | str | uuid.UUID) -> None:
        object.__setattr__(self, "ref_type", ref_type)
        object.__setattr__(self, "ref_id", to_ref_id(ref_id))

    def check(self, what: str) -> None:
        if not self.ref_type or not self.ref_id:
            raise InvalidRequestError(f"arbor: {what} needs a non-empty type and id")
        if len(self.ref_type.encode("utf-8")) > U16_MAX or len(self.ref_id) > U16_MAX:
            raise InvalidRequestError(f"arbor: {what} exceeds the u16 length prefix")

    def __str__(self) -> str:
        return f"{self.ref_type}/{_show_id(self.ref_id)}"


def _show_id(rid: bytes) -> str:
    try:
        s = rid.decode("utf-8")
        if s.isprintable():
            return s
    except UnicodeDecodeError:
        pass
    if len(rid) == 16:
        return str(uuid.UUID(bytes=rid))
    return rid.hex()


def ref_uuid(rid: bytes) -> uuid.UUID | None:
    """The id as a UUID when it is exactly 16 bytes (for example ref type "uuid"), else None."""
    return uuid.UUID(bytes=rid) if len(rid) == 16 else None
