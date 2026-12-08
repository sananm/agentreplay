import asyncio
import socket

import anyio

import httpx
import httpx2
import pytest

from agentreplay.context import Recorder, use
from agentreplay.guard import EgressBlocked, allowed_egress, install_guard, uninstall_guard
from agentreplay.transport import install, uninstall


def _patched():
    return (
        socket.getaddrinfo,
        socket.socket.connect,
        socket.socket.connect_ex,
        asyncio.BaseEventLoop.getaddrinfo,
        anyio.connect_tcp,
    )


_REAL = _patched()


@pytest.fixture
def lookups(monkeypatch):
    """Real DNS calls that got past the guard: the guard wraps whatever getaddrinfo it finds."""
    seen = []

    def fake(host, port, *args, **kwargs):
        seen.append((host, port))
        return _REAL[0]("127.0.0.1", port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return seen


@pytest.fixture
def guard():
    yield install_guard
    uninstall_guard()


def test_unwrapped_outbound_connection_raises_naming_host_and_call_site(lookups, guard):
    guard()
    with pytest.raises(EgressBlocked, match="smtp.example.com:25") as err:
        socket.create_connection(("smtp.example.com", 25))
    assert err.value.host == "smtp.example.com" and err.value.port == 25
    assert err.value.call_site.endswith(f"{__file__}:{err.tb.tb_lineno}")
    assert "allow_hosts" in str(err.value)
    assert lookups == []


@pytest.mark.parametrize("client", [httpx.AsyncClient, httpx2.AsyncClient])
@pytest.mark.asyncio
async def test_async_client_egress_surfaces_as_egressblocked_without_dns(lookups, guard, client):
    guard()
    async with client() as c:
        with pytest.raises(EgressBlocked, match="example.com:80") as err:  # not an anyio ExceptionGroup
            await c.get("http://example.com")
    # checked on the event loop, before the lookup moves to an executor thread with no user frame
    assert err.value.call_site.startswith(__file__)
    assert lookups == []


def test_literal_ip_connect_is_blocked(guard):
    guard()
    with socket.socket() as s, pytest.raises(EgressBlocked, match="192.0.2.1:443"):
        s.connect(("192.0.2.1", 443))
    with socket.socket() as s, pytest.raises(EgressBlocked):
        s.connect_ex(("192.0.2.1", 443))


def test_local_plumbing_stays_allowed(guard):
    guard()
    a, b = socket.socketpair()  # the event loop's self-pipe
    a.close(), b.close()
    asyncio.run(asyncio.sleep(0))
    with socket.socket(socket.AF_UNIX) as s, pytest.raises(FileNotFoundError):
        s.connect("/nonexistent/agentreplay.sock")  # tmp_path is too long for AF_UNIX on macOS
    socket.getaddrinfo(None, 0, flags=socket.AI_PASSIVE)  # binding a local server


def test_allow_hosts_admits_local_infrastructure_and_reports_it(lookups, guard):
    guard(allow_hosts=["127.0.0.1:5432", "LocalHost", "[::1]:6379"])
    socket.getaddrinfo("127.0.0.1", 5432)
    socket.getaddrinfo(b"127.0.0.1", "5432")  # bytes host and string port, as libraries pass them
    with pytest.raises(EgressBlocked):
        socket.getaddrinfo("127.0.0.1", 6379)  # same host, other port
    socket.getaddrinfo("localhost", 8000)  # host entry: any port
    socket.getaddrinfo("::1", 6379)
    with pytest.raises(EgressBlocked):
        socket.getaddrinfo("::1", 5432)
    assert allowed_egress() == ["127.0.0.1:5432", "localhost:8000", "::1:6379"]


def test_install_resets_the_report(lookups, guard):
    guard(allow_hosts=["localhost"])
    socket.getaddrinfo("localhost", 1)
    uninstall_guard()
    guard(allow_hosts=["localhost"])
    assert allowed_egress() == []


def test_uninstall_restores_normal_sockets(guard):
    guard()
    uninstall_guard()
    assert _patched() == _REAL


URL = "https://api.openai.com/v1/chat/completions"


async def agent(client):
    return (await client.post(URL, json={"q": 1})).json()


@pytest.mark.asyncio
async def test_guard_does_not_block_replayed_transport_traffic(guard, tmp_path):
    path = tmp_path / "run.journal"
    install()
    try:
        rec = Recorder.record_to(path)
        with use(rec):
            mock = httpx2.MockTransport(lambda r: httpx2.Response(200, json={"a": 1}))
            async with httpx2.AsyncClient(transport=mock) as c:
                assert await agent(c) == {"a": 1}
        rec.close()

        guard()
        rec = Recorder.replay_from(path)
        with use(rec):
            async with httpx2.AsyncClient() as c:  # the real network transport, served from the journal
                assert await agent(c) == {"a": 1}
        assert rec.report().divergences == []
        rec.close()
    finally:
        uninstall()


@pytest.fixture
def listener():
    with socket.create_server(("localhost", 0), family=socket.AF_INET6, dualstack_ipv6=True) as srv:
        yield srv.getsockname()[1]


@pytest.mark.parametrize("entry", ["localhost", "localhost:{port}"])
def test_an_allowed_hostname_can_actually_connect(guard, listener, entry):
    guard(allow_hosts=[entry.format(port=listener)])
    socket.create_connection(("localhost", listener)).close()  # connects to the resolved IP, not "localhost"
    assert allowed_egress() == [f"localhost:{listener}"]
    if ":" in entry:
        with socket.socket(socket.AF_INET6) as s, pytest.raises(EgressBlocked):
            s.connect(("::1", listener + 1))  # the resolved address is allowed on the allowed port only


@pytest.mark.asyncio
async def test_an_allowed_hostname_can_connect_from_asyncio(guard, listener):
    guard(allow_hosts=[f"localhost:{listener}"])
    _, writer = await asyncio.open_connection("localhost", listener)
    writer.close()
    await writer.wait_closed()


@pytest.mark.parametrize("client", [httpx.AsyncClient, httpx2.AsyncClient])
@pytest.mark.parametrize("url", ["http://192.0.2.1/", "http://[2001:db8::1]/"])
@pytest.mark.asyncio
async def test_async_client_to_a_literal_ip_raises_a_clean_egressblocked(guard, client, url):
    guard()
    async with client() as c:
        with pytest.raises(EgressBlocked) as err:  # anyio skips DNS for literal IPs and connects in a task group
            await c.get(url)
    assert err.value.call_site.startswith(__file__)


def test_allow_entries_with_service_names_and_lookups_without_a_port(lookups, guard):
    guard(allow_hosts=["db:http"])
    socket.getaddrinfo("db", 80)
    socket.getaddrinfo("db", None)  # resolve first, connect later: the connect is still checked


def test_uninstall_restores_another_tools_socket_patch(guard):
    def theirs(self, address):
        raise RuntimeError("theirs")

    socket.socket.connect = theirs
    try:
        guard()
        uninstall_guard()
        assert socket.socket.__dict__["connect"] is theirs
    finally:
        del socket.socket.connect
