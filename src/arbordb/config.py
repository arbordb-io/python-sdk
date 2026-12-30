"""Client connection settings."""

from __future__ import annotations

import ssl
from dataclasses import dataclass, field

from .errors import ConfigError

__all__ = ["Config", "DEFAULT_CONNECT_TIMEOUT", "DEFAULT_MAX_CONNS", "REDACTED_TOKEN"]

#: Shown in place of an API key.
REDACTED_TOKEN = "arb_…redacted"
#: Default most idle pooled connections.
DEFAULT_MAX_CONNS = 10
#: Default bound, in seconds, on one dial plus handshake.
DEFAULT_CONNECT_TIMEOUT = 10.0


@dataclass(frozen=True, repr=False)
class Config:
    """Connection settings. Connections use TLS unless ``plaintext`` is set.

    The token is never shown by ``repr`` or ``str``.
    """

    #: ``host:port``, for example ``<slug>.instances.arbordb.io:7474``. IPv6 as ``[::1]:7474``.
    addr: str
    #: The API key.
    token: str = field(default="", compare=False)
    #: The namespace every pooled connection is pinned to, at Auth, for its whole life.
    namespace: str = ""
    #: Sends the API key unencrypted; only for local development or a trusted private network.
    #: Without it the client dials TLS and refuses a server that does not speak it.
    plaintext: bool = False
    #: Disables verification of the server's certificate chain and host name, so anyone on the
    #: network path can impersonate the server and read the API key. Not for production; prefer
    #: ``ssl_context`` with your own CA. An error together with ``plaintext`` or ``ssl_context``.
    insecure_skip_verify: bool = False
    #: A base TLS context (for example with a private CA loaded, or a client certificate). Used as
    #: is, except that its minimum version is raised to TLS 1.2 if lower. An error together with
    #: ``plaintext``.
    ssl_context: ssl.SSLContext | None = field(default=None, compare=False)
    #: Most idle pooled connections; 0 or less means 10.
    max_conns: int = DEFAULT_MAX_CONNS
    #: Bound, in seconds, on one dial plus handshake; 0 or less means 10.
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT
    #: Default bound, in seconds, on one request (including any dial it needs); None means no
    #: bound. Every call's ``timeout`` overrides it.
    request_timeout: float | None = None

    def validate(self) -> None:
        """Refuses contradictory TLS settings and an unparseable address."""
        if self.plaintext and self.insecure_skip_verify:
            raise ConfigError(
                "arbor: plaintext and insecure_skip_verify are contradictory: plaintext has no certificate to verify"
            )
        if self.plaintext and self.ssl_context is not None:
            raise ConfigError("arbor: plaintext and ssl_context are contradictory: plaintext does not use TLS")
        if self.insecure_skip_verify and self.ssl_context is not None:
            raise ConfigError(
                "arbor: insecure_skip_verify and ssl_context are contradictory: set verification on the context itself"
            )
        self.host_port()

    def host_port(self) -> tuple[str, int]:
        """The host and port of ``addr``."""
        addr = self.addr
        if addr.startswith("["):
            host, sep, rest = addr[1:].partition("]")
            if not sep or not rest.startswith(":"):
                raise ConfigError(f"arbor: address {addr!r} is not [host]:port")
            port = rest[1:]
        else:
            host, sep, port = addr.rpartition(":")
            if not sep or ":" in host:
                raise ConfigError(f"arbor: address {addr!r} is not host:port (write IPv6 as [::1]:7474)")
        if not host or not (port.isascii() and port.isdigit()) or not 0 < int(port) < 65536:
            raise ConfigError(f"arbor: address {addr!r} is not host:port")
        return host, int(port)

    def pool_size(self) -> int:
        return self.max_conns if self.max_conns > 0 else DEFAULT_MAX_CONNS

    def dial_timeout(self) -> float:
        return self.connect_timeout if self.connect_timeout > 0 else DEFAULT_CONNECT_TIMEOUT

    def tls_context(self) -> ssl.SSLContext:
        """The TLS context used to dial."""
        if self.ssl_context is not None:
            ctx = self.ssl_context
        else:
            ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
            if self.insecure_skip_verify:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
        if ctx.minimum_version < ssl.TLSVersion.TLSv1_2:
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        return ctx

    def _redacted(self) -> str:
        tok = REDACTED_TOKEN if self.token else ""
        return (
            f"arbordb.Config(addr={self.addr!r}, token={tok!r}, namespace={self.namespace!r}, "
            f"plaintext={self.plaintext}, insecure_skip_verify={self.insecure_skip_verify}, "
            f"max_conns={self.max_conns}, connect_timeout={self.connect_timeout}, "
            f"request_timeout={self.request_timeout})"
        )

    def __repr__(self) -> str:
        return self._redacted()

    __str__ = __repr__
