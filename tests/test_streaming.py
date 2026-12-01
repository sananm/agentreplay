import asyncio
import gzip
import json
import time

import httpx
import httpx2
import openai
import pytest

from agentreplay.context import Recorder, use
from agentreplay.divergence import ReplayMiss
from agentreplay.events import Chunk
from agentreplay.streaming import iter_chunks, replay_stream
from agentreplay.transport import RecordingTransport, install, uninstall, unpack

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
        event = rec.journal.events()[0]
        return event, unpack(rec.blobs.get(event.response_blob))[1]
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
    event, body = await record(journal)
    assert ([c.size for c in event.chunks], body) == ([len(p) for p in PARTS], b"".join(PARTS))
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
    event, body = await record(journal)
    assert [c async for c in replay_stream(body, event.chunks)] == PARTS


@pytest.mark.asyncio
async def test_replay_through_the_client_keeps_chunk_boundaries(installed, journal):
    await record(journal)
    chunks, report = await replay(journal)
    assert (chunks, report.divergences, report.unconsumed) == (PARTS, [], [])


def test_sync_helper_keeps_chunk_boundaries():
    chunks = tuple(Chunk(delta_us=0, size=len(p)) for p in PARTS)
    assert list(iter_chunks(b"".join(PARTS), chunks)) == PARTS


def test_chunk_sizes_that_do_not_add_up_to_the_body_are_refused():
    with pytest.raises(ValueError, match="chunk sizes"):
        list(iter_chunks(b"short", (Chunk(delta_us=0, size=99),)))


@pytest.mark.asyncio
async def test_abandoning_a_stream_sets_terminated_early(journal):
    event, body = await record(journal, stop_after=1)
    assert event.terminated_early is True
    assert ([c.size for c in event.chunks], body) == ([len(PARTS[0])], PARTS[0])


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
    chunks_with_1s_deltas = tuple(Chunk(delta_us=1_000_000, size=len(p)) for p in PARTS)
    start = time.monotonic()
    [c async for c in replay_stream(b"".join(PARTS), chunks_with_1s_deltas)]
    assert time.monotonic() - start < 0.1


@pytest.mark.asyncio
async def test_a_streamed_response_is_one_blob_with_no_duplicate_copy(journal, tmp_path):
    await record(journal)
    blob_files = list((tmp_path / "run.journal.blobs").iterdir())
    assert len(blob_files) == 2  # the request and the response, however many chunks streamed


def sync_consume(client, stop_after=None):
    got = []
    with client.stream("POST", URL, json={"stream": True}) as r:
        for chunk in r.iter_raw():
            got.append(chunk)
            if stop_after is not None and len(got) == stop_after:
                break
    return got


class SyncParts(httpx2.SyncByteStream):
    def __iter__(self):
        yield from PARTS


def test_sync_client_stream_keeps_boundaries_and_flags_reading_past(installed, journal):
    rec = Recorder.record_to(journal)
    with use(rec), httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, stream=SyncParts()))) as c:
        sync_consume(c, stop_after=2)
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(500))) as c:
        assert sync_consume(c, stop_after=2) == PARTS[:2]
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec), httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(500))) as c:
        with pytest.raises(ReplayMiss, match="stopped reading"):
            sync_consume(c)
        with pytest.raises(ReplayMiss):  # halted: later calls re-raise
            c.get(URL)
    rec.close()


@pytest.mark.asyncio
async def test_gzip_stream_split_across_chunks_replays_decoded(installed, journal):
    payload = gzip.compress(b"data: " + b"x" * 200 + b"\n\n")
    pieces = [payload[i : i + 7] for i in range(0, len(payload), 7)]

    class Gzipped(httpx.AsyncByteStream):
        async def __aiter__(self):
            for piece in pieces:
                yield piece

    def handler(request):
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=Gzipped())

    async def lines(client):
        async with client.stream("GET", URL) as r:
            return [line async for line in r.aiter_lines()]

    rec = Recorder.record_to(journal)
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(handler), rec)) as c:
        recorded = await lines(c)
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            assert await lines(c) == recorded == ["data: " + "x" * 200, ""]
    rec.close()


@pytest.mark.asyncio
async def test_mid_stream_failure_with_chunks_replays_at_the_same_chunk(installed, journal):
    class Breaks(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield PARTS[0]
            yield PARTS[1]
            raise httpx.ReadError("peer closed")

    with pytest.raises(httpx.ReadError):
        await record(journal, handler=lambda r: httpx.Response(200, stream=Breaks()))
    got = []
    rec = Recorder.replay_from(journal)
    with use(rec), pytest.raises(httpx.ReadError):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            async with c.stream("POST", URL, json={"stream": True}) as r:
                async for chunk in r.aiter_raw():
                    got.append(chunk)
    rec.close()
    assert got == PARTS[:2]


CHUNK_TEMPLATE = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m"}


def openai_sse(request):
    deltas = ["Re", "fund", " issued"]
    events = [
        b"data: " + json.dumps({**CHUNK_TEMPLATE, "choices": [{"index": 0, "delta": {"content": d}}]}).encode() + b"\n\n"
        for d in deltas
    ] + [b"data: [DONE]\n\n"]

    class Events(httpx2.AsyncByteStream):
        async def __aiter__(self):
            for e in events:
                yield e

    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Events())


async def stream_answer(sdk):
    stream = await sdk.chat.completions.create(model="m", messages=[], stream=True)
    return "".join([c.choices[0].delta.content or "" async for c in stream])


@pytest.mark.asyncio
async def test_openai_streaming_replays_the_same_text(installed, journal):
    def sdk(handler):
        return openai.AsyncOpenAI(api_key="x", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))

    rec = Recorder.record_to(journal)
    with use(rec):
        recorded = await stream_answer(sdk(openai_sse))
    rec.close()
    rec = Recorder.replay_from(journal)
    with use(rec):
        replayed = await stream_answer(sdk(lambda r: httpx2.Response(500)))
    report = rec.report()
    rec.close()
    assert (recorded, replayed, report.divergences, report.unconsumed) == ("Refund issued", "Refund issued", [], [])


@pytest.mark.asyncio
async def test_gaps_measure_the_network_wait_not_the_consumers_own_work(journal):
    class Instant(httpx.AsyncByteStream):
        async def __aiter__(self):
            for part in PARTS:
                yield part  # the server sends everything at once

    rec = Recorder.record_to(journal)
    async with httpx.AsyncClient(transport=RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, stream=Instant())), rec)) as c:
        async with c.stream("GET", URL) as r:
            async for _ in r.aiter_raw():
                await asyncio.sleep(0.02)  # the consumer is slow
    event = rec.journal.events()[0]
    rec.close()
    assert all(c.delta_us < 10_000 for c in event.chunks)  # faithful timing must not replay the consumer's pace
