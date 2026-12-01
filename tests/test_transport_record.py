import asyncio
import gzip
import http.server
import threading
import json

import httpx
import httpx2
import openai
import pytest

from agentreplay.context import Recorder, is_beneath, use
from agentreplay.identity import request_hash
from agentreplay.transport import RecordingTransport, UnsupportedLibraryVersion, install, uninstall, unpack

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
CHAT = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m", "choices": []}
ALL_FOUR_CLIENT_CLASSES = [httpx.Client, httpx.AsyncClient, httpx2.Client, httpx2.AsyncClient]
SECRET = "sk-SECRET-123"


def ok_json(request):
    return httpx.Response(200, json={"answer": 42})


def ok_chat(request):
    return httpx2.Response(200, json=CHAT)


@pytest.fixture
def installed():
    install()
    yield
    uninstall()


@pytest.fixture
def rec(tmp_path):
    r = Recorder.record_to(tmp_path / "r.journal")
    yield r
    r.close()


@pytest.mark.asyncio
async def test_records_one_event_per_request_with_arrival_and_completion(rec):
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        r = await c.post(OPENAI_URL, json={"m": 1})
    assert r.json() == {"answer": 42}  # the client still receives the body
    e = rec.journal.events()[0]
    assert (e.kind, e.outcome, e.arrival_index, e.completion_index) == ("LLM", "ok", 0, 1)  # shared counter


@pytest.mark.asyncio
async def test_event_carries_hash_identity_task_and_provenance(rec):
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.post(OPENAI_URL, content=b'{"m":1}')
    e = rec.journal.events()[0]
    assert e.request_hash == request_hash("POST", OPENAI_URL, b'{"m":1}')
    assert ":test_event_carries_hash_identity_task_and_provenance+" in e.call_id
    assert (e.task_id, e.provenance, e.chunks) == (asyncio.current_task().get_name(), "transport", None)


@pytest.mark.asyncio
async def test_real_openai_sdk_client_is_captured(installed, rec):  # Review Focus
    sdk = openai.AsyncOpenAI(api_key="x", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(ok_chat)))
    with use(rec):
        await sdk.chat.completions.create(model="m", messages=[])
    assert [e.kind for e in rec.journal.events()] == ["LLM"]


@pytest.mark.parametrize("client_cls", ALL_FOUR_CLIENT_CLASSES)
def test_every_client_class_is_patched(client_cls, installed, rec):
    lib = httpx2 if client_cls.__module__.startswith("httpx2") else httpx
    mock = lib.MockTransport(lambda request: lib.Response(200, json={"answer": 42}))

    async def send_async():
        async with client_cls(transport=mock) as c:
            await c.get(OPENAI_URL)

    with use(rec):
        if client_cls.__name__.startswith("Async"):
            asyncio.run(send_async())
        else:
            with client_cls(transport=mock) as c:
                c.get(OPENAI_URL)
    assert [e.kind for e in rec.journal.events()] == ["LLM"]


@pytest.mark.asyncio
async def test_non_llm_host_is_recorded_as_tool(rec):
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.get("https://orders.internal.example/8812")
    assert rec.journal.events()[0].kind == "TOOL"


@pytest.mark.asyncio
async def test_http_error_is_recorded_as_exception_outcome_with_status(rec):
    def rate_limited(request):
        return httpx.Response(429, headers={"retry-after": "2"}, json={"error": "slow down"})

    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(rate_limited), rec)) as c:
        r = await c.post(OPENAI_URL, json={})
    assert (r.status_code, r.json()) == (429, {"error": "slow down"})
    e = rec.journal.events()[0]
    assert (e.outcome, e.error.status, e.error.headers["retry-after"]) == ("exception", 429, "2")
    assert e.response_blob is not None  # the error body is kept so replay can reproduce it


@pytest.mark.asyncio
async def test_transport_exception_is_recorded_and_reraised(rec):
    def unreachable(request):
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(unreachable), rec)) as c:
        with pytest.raises(httpx.ConnectError):
            await c.get(OPENAI_URL)
    e = rec.journal.events()[0]
    assert (e.outcome, e.error.type, e.error.status, e.response_blob) == ("exception", "ConnectError", None, None)


@pytest.mark.asyncio
async def test_credentials_never_reach_disk(rec, tmp_path):  # Review Focus
    headers = {"Authorization": f"Bearer {SECRET}", "x-api-key": SECRET, "api-key": SECRET}
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.post(f"https://generativelanguage.googleapis.com/v1/m:gen?key={SECRET}", headers=headers, json={})
    rec.close()
    assert not any(SECRET.encode() in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())


def test_missing_patch_point_raises_unsupported_library_version(monkeypatch):  # Review Focus
    original = httpx.AsyncClient._transport_for_url
    monkeypatch.delattr(httpx2.AsyncClient, "_transport_for_url")
    with pytest.raises(UnsupportedLibraryVersion, match="httpx2"):
        install()
    assert httpx.AsyncClient._transport_for_url is original  # refused before patching anything


def test_uninstall_restores_every_client_class():
    originals = [cls._transport_for_url for cls in ALL_FOUR_CLIENT_CLASSES]
    install()
    uninstall()
    assert [cls._transport_for_url for cls in ALL_FOUR_CLIENT_CLASSES] == originals


@pytest.mark.asyncio
async def test_no_active_recorder_passes_through_unrecorded(installed):
    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_json)) as c:
        assert (await c.get(OPENAI_URL)).json() == {"answer": 42}


@pytest.mark.asyncio
async def test_inner_request_runs_beneath_the_boundary(rec):
    seen = []

    def handler(request):
        seen.append(is_beneath())  # e.g. httpcore's time.monotonic() calls must not be journaled
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(handler), rec)) as c:
        await c.get(OPENAI_URL)
    assert seen == [True]


@pytest.mark.asyncio
async def test_each_sdk_retry_attempt_is_its_own_event(installed, rec):
    attempts = iter([503, 503, 200])

    def flaky(request):
        status = next(attempts)
        if status == 200:
            return httpx2.Response(200, json=CHAT)
        return httpx2.Response(status, headers={"retry-after-ms": "1"}, json={"error": "busy"})

    sdk = openai.AsyncOpenAI(
        api_key="x", max_retries=2, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(flaky))
    )
    with use(rec):
        await sdk.chat.completions.create(model="m", messages=[])
    events = rec.journal.events()
    assert len(events) == 3
    assert [e.error.status if e.error else None for e in events] == [503, 503, None]
    meta, body = unpack(rec.blobs.get(events[2].response_blob))
    assert (meta["status"], json.loads(body)) == (200, CHAT)


@pytest.mark.asyncio
async def test_userinfo_credentials_in_the_url_never_reach_disk(rec, tmp_path):
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.get(f"https://svc:{SECRET}@orders.internal.example/8812")
    rec.close()
    assert not any(SECRET.encode() in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())


@pytest.mark.asyncio
async def test_compressed_response_reaches_the_client_decoded_exactly_once(rec):
    payload = gzip.compress(json.dumps({"answer": 42}).encode())

    def gzipped(request):
        return httpx.Response(200, headers={"content-encoding": "gzip", "content-type": "application/json"}, content=payload)

    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(gzipped), rec)) as c:
        r = await c.get(OPENAI_URL)
    assert r.json() == {"answer": 42}
    meta, body = unpack(rec.blobs.get(rec.journal.events()[0].response_blob))
    # stored exactly as sent, with its encoding header, so replay serves the same bytes the client decoded
    assert (body, dict(meta["headers"])["content-encoding"]) == (payload, "gzip")


class _OpenEventStream(httpx.AsyncByteStream):
    """An SSE body that sends one event, then stays open until told to close."""

    def __init__(self, release: asyncio.Event):
        self._release = release

    async def __aiter__(self):
        yield b"data: first\n\n"
        await self._release.wait()


@pytest.mark.asyncio
async def test_long_lived_stream_is_delivered_live_while_recording(rec):  # MCP / SSE tools
    release = asyncio.Event()

    def sse(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_OpenEventStream(release))

    async def first_line():
        async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(sse), rec)) as c:
            async with c.stream("GET", "https://tools.example/sse") as r:
                async for line in r.aiter_lines():
                    release.set()
                    return line

    assert await asyncio.wait_for(first_line(), timeout=2) == "data: first"


@pytest.mark.asyncio
async def test_stream_closed_early_is_recorded_as_terminated_early_with_the_partial_body(rec):
    class TwoChunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"first|"
            yield b"second"

    async with httpx.AsyncClient(
        transport=RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, stream=TwoChunks())), rec)
    ) as c:
        async with c.stream("GET", OPENAI_URL) as r:
            async for chunk in r.aiter_raw():
                break
    e = rec.journal.events()[0]
    assert (e.terminated_early, unpack(rec.blobs.get(e.response_blob))[1]) == (True, b"first|")


@pytest.mark.asyncio
async def test_overlapping_requests_interleave_on_the_shared_counter(rec):  # Review Focus
    async def delayed(request):
        await asyncio.sleep(0.05 if request.url.path == "/slow" else 0.01)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(delayed), rec)) as c:
        await asyncio.gather(c.get("https://tools.example/slow"), c.get("https://tools.example/fast"))
    by_path = {unpack(rec.blobs.get(e.request_blob))[0]["url"].rsplit("/", 1)[1]: e for e in rec.journal.events()}
    assert (by_path["slow"].arrival_index, by_path["slow"].completion_index) == (0, 3)
    assert (by_path["fast"].arrival_index, by_path["fast"].completion_index) == (1, 2)


@pytest.mark.asyncio
async def test_request_hash_is_computed_after_redaction(rec):
    # lets CI replay with a different API key than the one used while recording
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.post(f"{OPENAI_URL}?key={SECRET}", content=b"{}")
    assert rec.journal.events()[0].request_hash == request_hash("POST", f"{OPENAI_URL}?key=REDACTED", b"{}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "param",
    ["X-Amz-Signature", "X-Amz-Credential", "X-Amz-Security-Token", "client_secret", "password",
     "refresh_token", "signature", "access_key", "api-key", "Authorization"],
)
async def test_credential_like_query_params_are_redacted_by_name_fragment(param, rec, tmp_path):
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(ok_json), rec)) as c:
        await c.get("https://tools.example/files", params={param: SECRET})
    rec.close()
    assert not any(SECRET.encode() in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())


@pytest.mark.asyncio
async def test_sync_client_in_a_worker_thread_is_recorded(installed, rec):
    # LangGraph runs sync nodes in executors that copy the context, so the recorder is active there
    def fetch():
        with httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200))) as c:
            return c.get(OPENAI_URL).status_code

    with use(rec):
        assert await asyncio.to_thread(fetch) == 200
    assert [e.kind for e in rec.journal.events()] == ["LLM"]


@pytest.fixture
def local_server():
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, so connection reuse is exercised

        def do_GET(self):
            body = self.path.encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.asyncio
async def test_real_network_requests_are_recorded_and_connections_reused(installed, rec, local_server):
    with use(rec):
        with httpx2.Client() as sync_client:
            assert [sync_client.get(f"{local_server}/s{i}").text for i in range(3)] == ["/s0", "/s1", "/s2"]
        async with httpx2.AsyncClient() as async_client:
            assert (await async_client.get(f"{local_server}/a0")).text == "/a0"
    bodies = [unpack(rec.blobs.get(e.response_blob))[1] for e in rec.journal.events()]
    assert bodies == [b"/s0", b"/s1", b"/s2", b"/a0"]
