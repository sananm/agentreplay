"""Replay socket guard: outbound connections the journal does not serve fail loudly, by name.

Checked at getaddrinfo (so no DNS query leaks, and async clients get a clean error rather than an
anyio happy-eyeballs ExceptionGroup), at anyio.connect_tcp (which skips DNS for literal IPs and
would wrap the error in a task group), and at socket.connect / connect_ex for literal addresses.
A connect is allowed to the addresses an allowed hostname resolved to.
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
_resolved: dict[tuple[str, int | None], str] = {}  # (address, allowed port or None) -> allowed hostname
_bypass = contextvars.ContextVar("agentreplay_guard_bypass", default=False)


def _host(host) -> str | None:
    if host is None:
        return None
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("ascii")  # keep xn-- labels as written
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
        return _host(host), _port(rest[1:]) if rest.startswith(":") else None
    if entry.count(":") == 1:
        host, port = entry.split(":")
        return _host(host), _port(port)
    return _host(entry), None  # host, or a bare IPv6 address


def _check(host, port) -> int | None | bool:
    """The matching entry's port (None: any port), or True when no entry is needed; raises if blocked."""
    host, port = _host(host), _port(port)
    if host is None or _bypass.get():  # passive lookup for binding a local server; socketpair internals
        return True
    for allowed_host, allowed_port in _allow:
        # a lookup without a port only resolves: the connect that follows is checked against the port
        if host == allowed_host and (allowed_port is None or port in (None, 0, allowed_port)):
            if port:
                _contacted[f"{host}:{port}"] = None
            return allowed_port
    for key in ((host, None), (host, port)):
        if key in _resolved:
            _contacted[f"{_resolved[key]}:{port}"] = None
            return True
    raise EgressBlocked(host, port, call_site())


def _getaddrinfo(real):
    @functools.wraps(real)
    def getaddrinfo(host, port, *args, **kwargs):
        allowed = _check(host, port)
        results = real(host, port, *args, **kwargs)
        if allowed is not True:  # an allow_hosts entry matched: its addresses may be connected to
            for *_, sockaddr in results:
                if isinstance(sockaddr, tuple):
                    _resolved[(_host(sockaddr[0]), allowed)] = _host(host)
        return results

    return getaddrinfo


def _loop_getaddrinfo(real):
    # asyncio resolves in an executor thread, where no user frame is on the stack: check here first
    @functools.wraps(real)
    async def getaddrinfo(self, host, port, *args, **kwargs):
        _check(host, port)
        return await real(self, host, port, *args, **kwargs)

    return getaddrinfo


def _connect_tcp(real):
    @functools.wraps(real)
    async def connect_tcp(remote_host, remote_port, *args, **kwargs):
        _check(remote_host, remote_port)
        return await real(remote_host, remote_port, *args, **kwargs)

    return connect_tcp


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
    _resolved.clear()
    if _originals is not None:
        return
    _originals = {
        "getaddrinfo": socket.getaddrinfo,
        "socketpair": socket.socketpair,
        "loop_getaddrinfo": asyncio.BaseEventLoop.getaddrinfo,
        # None: socket.socket inherits it from _socket.socket, so uninstall deletes the override
        "connect": socket.socket.__dict__.get("connect"),
        "connect_ex": socket.socket.__dict__.get("connect_ex"),
        "anyio": _import_anyio(),
    }
    socket.getaddrinfo = _getaddrinfo(socket.getaddrinfo)
    socket.socketpair = _socketpair(socket.socketpair)
    asyncio.BaseEventLoop.getaddrinfo = _loop_getaddrinfo(asyncio.BaseEventLoop.getaddrinfo)
    socket.socket.connect = _connect(socket.socket.connect)
    socket.socket.connect_ex = _connect(socket.socket.connect_ex)
    anyio = _originals["anyio"]
    if anyio is not None:
        _originals["connect_tcp"] = anyio.connect_tcp
        anyio.connect_tcp = _connect_tcp(anyio.connect_tcp)


def _import_anyio():
    try:
        import anyio
    except ImportError:
        return None
    return anyio


def uninstall_guard() -> None:
    global _originals
    if _originals is None:
        return
    socket.getaddrinfo = _originals["getaddrinfo"]
    socket.socketpair = _originals["socketpair"]
    asyncio.BaseEventLoop.getaddrinfo = _originals["loop_getaddrinfo"]
    for name in ("connect", "connect_ex"):
        if _originals[name] is None:
            delattr(socket.socket, name)
        else:
            setattr(socket.socket, name, _originals[name])
    if _originals["anyio"] is not None:
        _originals["anyio"].connect_tcp = _originals["connect_tcp"]
    _originals = None


def allowed_egress() -> list[str]:
    """Allowed host:port pairs actually contacted since install, for the replay report."""
    return list(_contacted)
