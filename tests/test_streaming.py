import asyncio
import time

import httpx
import pytest

from agentreplay.blobs import BlobStore
from agentreplay.context import Recorder, use
from agentreplay.divergence import ReplayMiss
from agentreplay.events import Chunk
from agentreplay.streaming import iter_chunks, replay_stream
from agentreplay.transport import RecordingTransport, install, uninstall

URL = "https://api.openai.com/v1/chat/completions"
PARTS = [b"data: one\n\n", b"data: two\n\n", b"data: three\n\n"]


class SlowSSE(httpx.AsyncByteStream):
    async def __aiter__(self):
        for i, part in enumerate(PARTS):
            if i:
                await asyncio.sleep(0.002)  # an instant mock can yield delta 0
            yield part


def sse(request):
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=SlowSSE())


@pytest.fixture
def installed():
    install()
    yield
    uninstall()


@pytest.fixture
def journal(tmp_path):
    return tmp_path / "run.journal"


async def consume(client, stop_after=None):
    """The streaming consumer under test: same call site while recording and replaying."""
    got = []
    async with client.stream("POST", URL, json={"stream": True}) as r:
        async for chunk in r.aiter_raw():
            got.append(chunk)
            if stop_after is not None and len(got) == stop_after:
                break
    return got


async def record(journal, handler=sse, stop_after=None):
    rec = Recorder.record_to(journal)
    try:
        async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(handler), rec)) as c:
            await consume(c, stop_after)
        return rec.journal.events()[0], rec.blobs
    finally:
        rec.close()


async def replay(journal, stop_after=None):
    rec = Recorder.replay_from(journal)
    try:
        with use(rec):
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
                return await consume(c, stop_after), rec.report()
    finally:
        rec.close()


@pytest.mark.asyncio
async def test_chunks_and_inter_chunk_deltas_are_recorded(journal):
    event, blobs = await record(journal)
    assert [blobs.get(c.blob) for c in event.chunks] == PARTS
    assert [c.delta_us >= 1_000 for c in event.chunks[1:]] == [True, True]


@pytest.mark.asyncio
async def test_deltas_use_the_real_clock_even_if_it_is_patched_later(journal, monkeypatch):
    monkeypatch.setattr(time, "perf_counter_ns", lambda: 0)  # e.g. a virtual clock installed after import
    event, _ = await record(journal)
    assert all(c.delta_us >= 1_000 for c in event.chunks[1:])


@pytest.mark.asyncio
async def test_a_body_that_arrives_in_one_piece_records_no_chunks(journal):
    event, _ = await record(journal, handler=lambda r: httpx.Response(200, json={"a": 1}))
    assert event.chunks is None


@pytest.mark.asyncio
async def test_replay_yields_identical_chunk_sequence(journal):
    event, blobs = await record(journal)
    assert [c async for c in replay_stream(event.chunks, blobs)] == PARTS


@pytest.mark.asyncio
async def test_replay_through_the_client_keeps_chunk_boundaries(installed, journal):
    await record(journal)
    chunks, report = await replay(journal)
    assert (chunks, report.divergences, report.unconsumed) == (PARTS, [], [])


def test_sync_replay_keeps_chunk_boundaries(tmp_path):
    store = BlobStore(tmp_path)
    chunks = tuple(Chunk(delta_us=0, blob=store.put(p)) for p in PARTS)
    assert list(iter_chunks(chunks, store)) == PARTS


@pytest.mark.asyncio
async def test_abandoning_a_stream_sets_terminated_early(journal):
    event, blobs = await record(journal, stop_after=1)
    assert event.terminated_early is True
    assert [blobs.get(c.blob) for c in event.chunks] == PARTS[:1]


@pytest.mark.asyncio
async def test_replaying_an_abandoned_stream_up_to_the_same_point_matches(installed, journal):
    await record(journal, stop_after=1)
    chunks, report = await replay(journal, stop_after=1)
    assert (chunks, report.divergences) == (PARTS[:1], [])


@pytest.mark.asyncio
async def test_reading_past_where_the_recording_stopped_is_a_divergence(installed, journal):
    # the recording only has what the original consumer read; ending the stream there would be a silent lie
    await record(journal, stop_after=1)
    with pytest.raises(ReplayMiss, match="stopped reading"):
        await replay(journal)


@pytest.mark.asyncio
async def test_default_replay_is_instant(tmp_path):
    store = BlobStore(tmp_path)
    chunks_with_1s_deltas = tuple(Chunk(delta_us=1_000_000, blob=store.put(p)) for p in PARTS)
    start = time.monotonic()
    [c async for c in replay_stream(chunks_with_1s_deltas, store)]
    assert time.monotonic() - start < 0.1
