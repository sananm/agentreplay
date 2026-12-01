import asyncio
import dataclasses
import datetime
import time
from time import time as early_time  # a library-style import-time binding, rebound by install_clock

import httpx
import httpx2
import openai
import pytest

from agentreplay.clock import ConcurrentJournalRefused, install_clock, uninstall_clock
from agentreplay.context import Recorder, use
from agentreplay.divergence import ReplayMiss
from agentreplay.events import Chunk, Event
from agentreplay.journal import Journal
from agentreplay.streaming import replay_stream
from agentreplay.transport import install, uninstall

REAL_PERF_COUNTER = time.perf_counter  # captured before any install; never measure with a patched clock
URL = "https://api.openai.com/v1/chat/completions"
CHAT = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m", "choices": []}


@pytest.fixture
def journal(tmp_path):
    return tmp_path / "run.journal"


@pytest.fixture
def patched():
    install()
    yield
    uninstall_clock()
    uninstall()


def run_recorded(journal, agent):
    rec = Recorder.record_to(journal)
    install_clock(rec)
    try:
        with use(rec):
            return agent(), rec.journal.events()
    finally:
        rec.close()


def run_replayed(journal, agent):
    rec = Recorder.replay_from(journal)
    install_clock(rec)
    try:
        with use(rec):
            result = agent()
        return result, rec.report()
    finally:
        rec.close()


def read_twice_around_a_sleep(seconds):
    before = time.time()
    time.sleep(seconds)
    return before, time.time()


def test_recorded_now_is_served_on_replay(patched, journal):
    (recorded, _), events = run_recorded(journal, lambda: read_twice_around_a_sleep(0))
    (replayed, _), report = run_replayed(journal, lambda: read_twice_around_a_sleep(0))
    assert (replayed, [e.kind for e in events], report.unconsumed) == (recorded, ["TIME", "TIME"], [])


def test_sleep_returns_immediately_on_replay_but_time_still_advances_as_recorded(patched, journal):
    (r_before, r_after), _ = run_recorded(journal, lambda: read_twice_around_a_sleep(0.2))
    start = REAL_PERF_COUNTER()
    (before, after), _ = run_replayed(journal, lambda: read_twice_around_a_sleep(0.2))
    assert REAL_PERF_COUNTER() - start < 0.1
    assert after - before == pytest.approx(r_after - r_before) and after - before >= 0.2


def test_async_sleep_is_instant_on_replay(patched, journal):
    async def agent():
        before = time.time()
        await asyncio.sleep(0.2)
        return time.time() - before

    recorded, _ = run_recorded(journal, lambda: asyncio.run(agent()))
    start = REAL_PERF_COUNTER()
    replayed, _ = run_replayed(journal, lambda: asyncio.run(agent()))
    assert (replayed, REAL_PERF_COUNTER() - start < 0.1) == (recorded, True)


def test_event_loop_timers_still_fire_while_monotonic_is_served(patched, journal):
    # verified failure mode: loop.time() calls time.monotonic(); serving a recorded value freezes the loop
    async def agent():
        time.monotonic()
        await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, time.sleep, 0), timeout=1)
        loop = asyncio.get_running_loop()
        fired = loop.create_future()
        loop.call_later(0.05, fired.set_result, True)
        return await asyncio.wait_for(fired, timeout=1)

    run_recorded(journal, lambda: asyncio.run(agent()))
    assert run_replayed(journal, lambda: asyncio.run(agent()))[0] is True


def test_early_bound_time_is_rebound(patched, journal):
    recorded, events = run_recorded(journal, lambda: early_time())
    replayed, _ = run_replayed(journal, lambda: early_time())
    assert (replayed, len(events)) == (recorded, 1)


def test_datetime_now_is_recorded_and_served(patched, journal):
    recorded, _ = run_recorded(journal, lambda: datetime.datetime.now(datetime.timezone.utc))
    replayed, _ = run_replayed(journal, lambda: datetime.datetime.now(datetime.timezone.utc))
    assert replayed == recorded
    assert isinstance(replayed, datetime.datetime) and isinstance(datetime.datetime(2026, 1, 1), datetime.datetime)


def test_a_timestamp_in_a_prompt_replays_without_divergence(patched, journal):
    def agent():
        with httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=CHAT))) as c:
            return c.post(URL, json={"prompt": f"It is {datetime.datetime.now().isoformat()}"}).json()

    run_recorded(journal, agent)
    result, report = run_replayed(journal, agent)
    assert (result, report.divergences, report.unconsumed) == (CHAT, [], [])


def test_clock_calls_beneath_a_boundary_are_not_journaled(patched, journal):
    def agent():
        first = time.time()

        def handler(request):
            time.monotonic()  # stands in for httpcore's own timing calls during the real request
            return httpx.Response(200)

        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            c.get(URL)
        return first, time.time()

    recorded, events = run_recorded(journal, agent)
    # the handler's monotonic() ran beneath the boundary; client-level reads (e.g. cookie expiry) are journaled
    assert [e.kind for e in events].count("LLM") == 1
    assert not [e for e in events if e.kind == "TIME" and "time.monotonic" in e.value]
    replayed, report = run_replayed(journal, agent)
    assert (replayed, report.unconsumed) == (recorded, [])


def test_an_extra_clock_read_on_replay_is_a_divergence(patched, journal):
    run_recorded(journal, lambda: time.time())
    with pytest.raises(ReplayMiss, match="clock"):
        run_replayed(journal, lambda: (time.time(), time.time()))


def test_a_clock_read_from_different_code_is_a_divergence(patched, journal):
    run_recorded(journal, lambda: time.time())
    with pytest.raises(ReplayMiss, match="clock"):
        run_replayed(journal, lambda: time.monotonic())


def test_sdk_retries_replay_without_real_backoff(patched, journal):
    attempts = iter([503, 503, 200])

    def flaky(request):
        status = next(attempts)
        return httpx2.Response(status, json=CHAT if status == 200 else {"error": "busy"})  # real backoff: ~0.5 s + 1 s

    def agent(handler):
        def run():
            sdk = openai.OpenAI(api_key="x", max_retries=2, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
            return sdk.chat.completions.create(model="m", messages=[]).id

        return run

    run_recorded(journal, agent(flaky))
    start = REAL_PERF_COUNTER()
    result, report = run_replayed(journal, agent(lambda r: httpx2.Response(500)))
    assert (result, report.unconsumed, REAL_PERF_COUNTER() - start < 0.3) == ("c1", [], True)


def test_clock_is_untouched_without_an_active_recorder(patched):
    assert abs(time.time() - datetime.datetime.now().timestamp()) < 1


def test_uninstall_restores_the_real_clock(patched):
    rec_time, rec_datetime = time.time, datetime.datetime
    install_clock(None)
    uninstall_clock()
    assert (time.time, datetime.datetime, early_time) == (rec_time, rec_datetime, rec_time)


@pytest.mark.asyncio
async def test_faithful_timing_waits_the_recorded_gaps_without_a_virtual_clock():
    chunks = (Chunk(delta_us=50_000, size=1), Chunk(delta_us=50_000, size=1))
    start = REAL_PERF_COUNTER()
    assert [c async for c in replay_stream(b"ab", chunks, faithful_timing=True)] == [b"a", b"b"]
    assert REAL_PERF_COUNTER() - start >= 0.09


def test_faithful_timing_is_instant_under_the_replay_clock(patched, journal):
    run_recorded(journal, lambda: None)
    chunks = (Chunk(delta_us=1_000_000, size=1), Chunk(delta_us=1_000_000, size=1))

    async def consume():
        return [c async for c in replay_stream(b"ab", chunks, faithful_timing=True)]

    start = REAL_PERF_COUNTER()
    assert run_replayed(journal, lambda: asyncio.run(consume()))[0] == [b"a", b"b"]
    assert REAL_PERF_COUNTER() - start < 0.1


def _event(seq, arrival, completion, task="Task-1"):
    return Event(
        seq=seq, arrival_index=arrival, completion_index=completion, call_id=f"agent:step+0#{seq}", kind="LLM",
        outcome="ok", request_hash="a" * 64, request_blob=None, response_blob=None, error=None, chunks=None,
        terminated_early=False, started_at=0.0, ended_at=0.0, task_id=task, parent_task_id=None, provenance="transport",
    )


def _journal_of(path, *events):
    with Journal.create(path) as j:
        for e in events:
            j.append(e)
    return path


def test_sequential_multi_task_journal_is_accepted(journal):  # Review Focus
    path = _journal_of(journal, _event(0, 0, 1, "Task-1"), _event(1, 2, 3, "Task-2"))  # 2 task ids, no overlap
    rec = Recorder.replay_from(path)
    install_clock(rec)
    uninstall_clock()
    rec.close()


@pytest.mark.parametrize(
    "events",
    [
        [(0, 0, 2), (1, 1, 3)],  # arrival 0, arrival 1, completion 2, completion 3
        [(0, 0, 4), (1, 1, 2), (2, 3, 5)],  # nested: A arrives, B arrives and completes, C arrives, A completes
    ],
)
def test_overlapping_journal_is_refused_before_patching_with_a_message_naming_m3(journal, events):  # Review Focus
    rec = Recorder.replay_from(_journal_of(journal, *[_event(*e) for e in events]))
    real_time = time.time
    with pytest.raises(ConcurrentJournalRefused, match="M3"):
        install_clock(rec)
    rec.close()
    assert time.time is real_time


def test_clock_reads_while_a_stream_is_being_read_are_not_concurrency(patched, journal):
    # an agent timing each token reads the clock while the call is still in flight: same task, sequential
    def agent():
        stamps = []
        stream = httpx.ByteStream(b"chunk")
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=stream))) as c:
            with c.stream("GET", URL) as r:
                for _ in r.iter_raw():
                    stamps.append(time.time())
        return stamps

    recorded, _ = run_recorded(journal, agent)
    replayed, report = run_replayed(journal, agent)
    assert (replayed, report.unconsumed) == (recorded, [])
