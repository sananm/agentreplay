import json
import os

import anthropic
import httpx
import httpx2
import openai
import pytest

from agentreplay.context import Recorder, use
from agentreplay.divergence import ReplayMiss, find_replay_miss
from agentreplay.transport import RecordingTransport, install, uninstall

URL = "https://api.openai.com/v1/chat/completions"
CHAT = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m", "choices": []}


@pytest.fixture
def installed():
    install()
    yield
    uninstall()


async def agent(client, bodies):
    """The 'agent under test': the same call sites run while recording and while replaying."""
    return [await client.post(URL, json=body) for body in bodies]


async def record(path, handler, bodies):
    rec = Recorder.record_to(path)
    try:
        async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(handler), rec)) as c:
            await agent(c, bodies)
    finally:
        rec.close()


def answer(request):
    return httpx.Response(200, json={"echo": json.loads(request.content)})


class Network:
    """A transport that counts hits: replay must never reach it."""

    def __init__(self):
        self.hits = 0

    def __call__(self, request):
        self.hits += 1
        return httpx.Response(500)


@pytest.fixture
def journal(tmp_path):
    return tmp_path / "run.journal"


async def replay(journal, bodies, network=None):
    network = network or Network()
    rec = Recorder.replay_from(journal)
    try:
        with use(rec):
            async with httpx.AsyncClient(transport=httpx.MockTransport(network)) as c:
                return await agent(c, bodies), rec
    except BaseException:
        rec.close()
        raise


@pytest.mark.asyncio
async def test_replay_serves_recorded_body_without_touching_the_network(installed, journal):
    await record(journal, answer, [{"m": 1}])
    network = Network()
    responses, rec = await replay(journal, [{"m": 1}], network)
    assert ([r.json() for r in responses], network.hits) == ([{"echo": {"m": 1}}], 0)
    rec.close()


@pytest.mark.asyncio
async def test_recorded_error_is_reproduced_at_the_same_point_with_its_body(installed, journal):
    await record(journal, lambda r: httpx.Response(429, headers={"retry-after": "2"}, json={"error": "slow"}), [{"m": 1}])
    (response,), rec = await replay(journal, [{"m": 1}])
    assert (response.status_code, response.headers["retry-after"], response.json()) == (429, "2", {"error": "slow"})
    rec.close()


@pytest.mark.asyncio
async def test_recorded_transport_failure_is_reraised_as_the_same_exception(installed, journal):
    def unreachable(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(httpx.ConnectError):
        await record(journal, unreachable, [{"m": 1}])
    with pytest.raises(httpx.ConnectError, match="connection refused"):
        await replay(journal, [{"m": 1}])


@pytest.mark.asyncio
async def test_extra_call_raises_named_divergence_not_indexerror(installed, journal):  # Review Focus
    await record(journal, answer, [{"m": 1}])
    with pytest.raises(ReplayMiss) as exc:
        await replay(journal, [{"m": 1}, {"m": 2}])
    assert exc.value.divergence.kind == "unmatched_request"
    assert "test_transport_replay.py" in exc.value.divergence.call_site


@pytest.mark.asyncio
async def test_unconsumed_events_are_reported_not_ignored(installed, journal):  # Review Focus
    await record(journal, answer, [{"m": 1}, {"m": 2}])
    _, rec = await replay(journal, [{"m": 1}])
    assert len(rec.report().unconsumed) == 1
    rec.close()


@pytest.mark.asyncio
async def test_structural_match_with_body_mismatch_reports_a_field_level_diff(installed, journal):
    await record(journal, answer, [{"model": "m", "messages": [{"content": "refund order 8812"}]}])
    with pytest.raises(ReplayMiss) as exc:
        await replay(journal, [{"model": "m", "messages": [{"content": "refund order 9999"}]}])
    d = exc.value.divergence
    assert d.kind == "request_changed"
    assert "messages[0].content" in d.detail and "8812" in d.detail and "9999" in d.detail


@pytest.mark.asyncio
async def test_same_request_from_a_moved_call_site_is_served_by_hash(installed, journal):
    await record(journal, answer, [{"m": 1}])
    rec = Recorder.replay_from(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(Network())) as c:
            moved = await c.post(URL, json={"m": 1})  # different line than agent(): no structural match
    assert moved.json() == {"echo": {"m": 1}}
    rec.close()


@pytest.mark.asyncio
async def test_divergences_are_collected_in_the_report(installed, journal):
    await record(journal, answer, [{"m": 1}])
    rec = Recorder.replay_from(journal)
    with pytest.raises(ReplayMiss):
        with use(rec):
            async with httpx.AsyncClient(transport=httpx.MockTransport(Network())) as c:
                await agent(c, [{"m": 1}, {"m": 2}])
    assert [d.kind for d in rec.report().divergences] == ["unmatched_request"]
    rec.close()


@pytest.mark.asyncio
async def test_report_is_written_to_its_own_file_never_the_journal(installed, journal, tmp_path):
    await record(journal, answer, [{"m": 1}, {"m": 2}])
    _, rec = await replay(journal, [{"m": 1}])
    before = journal.read_bytes()
    rec.report().write(tmp_path / "report.json")
    with pytest.raises(ValueError, match="journal"):
        rec.report().write(journal)
    rec.close()
    assert json.loads((tmp_path / "report.json").read_text())["unconsumed"][0]["seq"] == 1
    assert journal.read_bytes() == before


def test_sync_client_replays(installed, journal):
    rec = Recorder.record_to(journal)
    with use(rec), httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=CHAT))) as c:
        c.post(URL, json={})
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(500))) as c:
        assert c.post(URL, json={}).json() == CHAT
    rec.close()


async def sdk_call(sdk, prompt):
    return await sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": prompt}])


@pytest.mark.asyncio
async def test_divergence_inside_the_openai_sdk_surfaces_as_replay_miss(installed, journal):
    # the SDK wraps httpx2.RequestError into APIConnectionError; a divergence must not be disguised that way
    def sdk(handler):
        return openai.AsyncOpenAI(api_key="x", max_retries=2, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))

    rec = Recorder.record_to(journal)
    with use(rec):
        await sdk_call(sdk(lambda r: httpx2.Response(200, json=CHAT)), "refund 8812")
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), pytest.raises(ReplayMiss) as exc:
        await sdk_call(sdk(lambda r: httpx2.Response(500)), "refund 9999")
    assert exc.value.divergence.kind == "request_changed"
    rec.close()


MESSAGE = {
    "id": "m1", "type": "message", "role": "assistant", "content": [], "model": "claude",
    "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
}


async def anthropic_call(client, prompt):
    return await client.messages.create(model="claude", max_tokens=8, messages=[{"role": "user", "content": prompt}])


@pytest.mark.asyncio
async def test_divergence_inside_the_anthropic_sdk_halts_replay_and_is_findable(installed, journal):
    # anthropic wraps *any* transport exception in APIConnectionError and retries it
    def client(handler):
        return anthropic.AsyncAnthropic(
            api_key="x", max_retries=1, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        )

    rec = Recorder.record_to(journal)
    with use(rec):
        await anthropic_call(client(lambda r: httpx2.Response(200, json=MESSAGE)), "refund 8812")
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), pytest.raises(Exception) as exc:
        await anthropic_call(client(lambda r: httpx2.Response(500)), "refund 9999")
    miss = find_replay_miss(exc.value)
    assert miss is not None and miss.divergence.kind == "request_changed"
    assert [d.kind for d in rec.report().divergences] == ["request_changed"]  # SDK retries add nothing
    rec.close()


def test_find_replay_miss_returns_none_for_unrelated_errors():
    assert find_replay_miss(ValueError("x")) is None


@pytest.mark.asyncio
async def test_failure_while_reading_the_body_is_replayed_as_that_failure(installed, journal):
    class BreaksMidBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"partial":'
            raise httpx.ReadError("peer closed connection")

    with pytest.raises(httpx.ReadError):
        await record(journal, lambda r: httpx.Response(200, stream=BreaksMidBody()), [{"m": 1}])
    with pytest.raises(httpx.ReadError, match="peer closed"):
        await replay(journal, [{"m": 1}])


@pytest.mark.asyncio
async def test_replayed_body_can_be_read_raw(installed, journal):
    await record(journal, answer, [{"m": 1}])
    rec = Recorder.replay_from(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(Network())) as c:
            async with c.stream("POST", URL, json={"m": 1}) as r:
                assert b"".join([chunk async for chunk in r.aiter_raw()]) == b'{"echo":{"m":1}}'
    rec.close()


async def step_x(c):
    return await c.post(URL, json={"q": "same"})


async def step_y(c):
    return await c.post(URL, json={"q": "same"})


async def step_z(c):
    return await c.post(URL, json={"q": "same"})


@pytest.mark.asyncio
async def test_a_call_whose_recording_was_taken_by_hash_fallback_names_the_taker(installed, journal):
    responses = iter([{"n": 0}, {"n": 1}])
    rec = Recorder.record_to(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=next(responses)))) as c:
            await step_x(c)
            await step_y(c)
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), pytest.raises(ReplayMiss) as exc:
        async with httpx.AsyncClient(transport=httpx.MockTransport(Network())) as c:
            await step_z(c)  # a new step, identical request: takes step_x's recording by hash
            await step_x(c)
    assert "step_z" in exc.value.divergence.detail and "step_x" in exc.value.divergence.detail
    rec.close()


async def ask_twice_at_one_site(c):
    return [await c.post(URL, json={"q": "same"}) for _ in range(2)]


@pytest.mark.asyncio
async def test_hash_fallback_serves_identical_requests_in_recorded_order(installed, journal):
    responses = iter([{"n": 0}, {"n": 1}])
    rec = Recorder.record_to(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=next(responses)))) as c:
            await ask_twice_at_one_site(c)
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(Network())) as c:
            moved = [await c.post(URL, json={"q": "same"}) for _ in range(2)]  # moved: hash fallback only
    assert [r.json()["n"] for r in moved] == [0, 1]
    rec.close()


@pytest.mark.asyncio
async def test_sdk_retry_sequence_replays_attempt_for_attempt(installed, journal):
    attempts = iter([503, 503, 200])

    def flaky(request):
        status = next(attempts)
        body = CHAT if status == 200 else {"error": "busy"}
        return httpx2.Response(status, headers={"retry-after-ms": "1"}, json=body)

    def sdk(handler):
        return openai.AsyncOpenAI(api_key="x", max_retries=2, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))

    rec = Recorder.record_to(journal)
    with use(rec):
        await sdk_call(sdk(flaky), "refund 8812")
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec):
        result = await sdk_call(sdk(lambda r: httpx2.Response(500)), "refund 8812")
    assert (result.id, rec.report().unconsumed) == ("c1", [])
    rec.close()


@pytest.mark.asyncio
async def test_diff_of_a_long_prompt_shows_the_part_that_changed(installed, journal):
    preamble = "You are a careful refunds assistant. " * 60
    await record(journal, answer, [{"system": preamble + "user id 1111"}])
    with pytest.raises(ReplayMiss) as exc:
        await replay(journal, [{"system": preamble + "user id 2222"}])
    assert "1111" in exc.value.divergence.detail and "2222" in exc.value.divergence.detail


@pytest.mark.asyncio
async def test_report_refuses_another_name_for_the_journal_file(installed, journal, tmp_path):
    await record(journal, answer, [{"m": 1}])
    alias = tmp_path / "alias.journal"
    os.link(journal, alias)  # a hard link (or a case variant on macOS) names the same file
    _, rec = await replay(journal, [{"m": 1}])
    with pytest.raises(ValueError, match="journal"):
        rec.report().write(alias)
    rec.close()
