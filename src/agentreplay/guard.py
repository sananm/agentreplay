"""Replay socket guard: outbound connections the journal does not serve fail loudly, by name.

Checked at getaddrinfo (so no DNS query leaks, and async clients get a clean error rather than an
anyio happy-eyeballs ExceptionGroup) and at socket.connect / connect_ex for literal addresses.
AF_UNIX and socketpair stay allowed: the event loop's self-pipe uses them.

Not covered: uvloop (resolves and connects in libuv), UDP sendto, sockets created before install
that bypass socket.socket (raw _socket.socket).
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import socket
from collections.abc import Iterable

from agentreplay.identity import call_site


class EgressBlocked(Exception):
    def __init__(self, host: str, port: int | str | None, site: str):
        self.host, self.port, self.call_site = host, port, site
        super().__init__(
            f"replay blocked an outbound connection to {host}:{port} from {site}: the journal does not "
            f"serve it. Wrap the call in a boundary, or add the host to allow_hosts if it is local "
            f"infrastructure."
        )


_originals: dict | None = None
_allow: list[tuple[str, int | None]] = []
_contacted: dict[str, None] = {}  # ordered set
_bypass = contextvars.ContextVar("agentreplay_guard_bypass", default=False)


def _host(host) -> str | None:
    if host is None:
        return None
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("idna")
    return host.strip("[]").rstrip(".").lower()


def _port(port) -> int | str | None:
    if isinstance(port, (bytes, bytearray)):
        port = port.decode()
    if isinstance(port, str):
        if port.isdigit():
            return int(port)
        try:
            return socket.getservbyname(port)
        except OSError:
            return port
    return port


def _parse(entry: str) -> tuple[str, int | None]:
    if entry.startswith("["):  # [v6] or [v6]:port
        host, _, rest = entry[1:].partition("]")
        return _host(host), int(rest[1:]) if rest.startswith(":") else None
    if entry.count(":") == 1:
        host, port = entry.split(":")
        return _host(host), int(port)
    return _host(entry), None  # host, or a bare IPv6 address


def _check(host, port) -> None:
    host, port = _host(host), _port(port)
    if host is None or _bypass.get():  # passive lookup for binding a local server; socketpair internals
        return
    for allowed_host, allowed_port in _allow:
        if host == allowed_host and allowed_port in (None, port):
            _contacted[f"{host}:{port}"] = None
            return
    raise EgressBlocked(host, port, call_site())


def _getaddrinfo(real):
    @functools.wraps(real)
    def getaddrinfo(host, port, *args, **kwargs):
        _check(host, port)
        return real(host, port, *args, **kwargs)

    return getaddrinfo


def _loop_getaddrinfo(real):
    # asyncio resolves in an executor thread, where no user frame is on the stack: check here first
    @functools.wraps(real)
    async def getaddrinfo(self, host, port, *args, **kwargs):
        _check(host, port)
        return await real(self, host, port, *args, **kwargs)

    return getaddrinfo


def _connect(real):
    @functools.wraps(real)
    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(address[0], address[1])
        return real(self, address)

    return connect


def _socketpair(real):
    # where socketpair is emulated over a loopback TCP connect (Windows), that connect is plumbing
    @functools.wraps(real)
    def socketpair(*args, **kwargs):
        token = _bypass.set(True)
        try:
            return real(*args, **kwargs)
        finally:
            _bypass.reset(token)

    return socketpair


def install_guard(allow_hosts: Iterable[str] = ()) -> None:
    global _originals
    _allow[:] = [_parse(entry) for entry in allow_hosts]
    _contacted.clear()
    if _originals is not None:
        return
    _originals = {
        "getaddrinfo": socket.getaddrinfo,
        "socketpair": socket.socketpair,
        "loop_getaddrinfo": asyncio.BaseEventLoop.getaddrinfo,
    }
    socket.getaddrinfo = _getaddrinfo(socket.getaddrinfo)
    socket.socketpair = _socketpair(socket.socketpair)
    asyncio.BaseEventLoop.getaddrinfo = _loop_getaddrinfo(asyncio.BaseEventLoop.getaddrinfo)
    # socket.socket inherits these from _socket.socket; uninstall deletes the overrides
    socket.socket.connect = _connect(socket.socket.connect)
    socket.socket.connect_ex = _connect(socket.socket.connect_ex)


def uninstall_guard() -> None:
    global _originals
    if _originals is None:
        return
    socket.getaddrinfo = _originals["getaddrinfo"]
    socket.socketpair = _originals["socketpair"]
    asyncio.BaseEventLoop.getaddrinfo = _originals["loop_getaddrinfo"]
    del socket.socket.connect, socket.socket.connect_ex
    _originals = None


def allowed_egress() -> list[str]:
    """Allowed host:port pairs actually contacted since install, for the replay report."""
    return list(_contacted)
