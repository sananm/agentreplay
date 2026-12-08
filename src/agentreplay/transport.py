"""httpx/httpx2 transport interception: one journal event per request attempt (spec §5.4)."""

from __future__ import annotations

import asyncio
import collections
import functools
import importlib
import importlib.metadata
import json
import threading
import time
from typing import Any

from agentreplay.context import (
    Recorder, active, beneath, current_task_name, is_beneath, parent_task_name, rng_fingerprint,
)
from agentreplay.divergence import ReplayMiss, diff_requests
from agentreplay.events import Chunk, ErrorInfo, Event
from agentreplay.identity import call_id, request_hash
from agentreplay.streaming import ChunkRecorder, iter_chunks, replay_stream

_real_time = time.time  # boundary timestamps read the real clock, never a patched one

LLM_HOSTS = frozenset({"api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com"})
# Journals are committed and shared: only these request headers are ever persisted.
_KEEP_REQUEST_HEADERS = frozenset({"content-type", "accept", "openai-beta", "anthropic-version", "anthropic-beta"})
# A query param whose name contains any of these is a credential (X-Amz-Signature, client_secret, api-key, ...).
_SECRET_FRAGMENTS = ("key", "token", "secret", "sig", "password", "credential", "auth")
_DROP_RESPONSE_HEADERS = frozenset({"set-cookie"})


class UnsupportedLibraryVersion(Exception):
    pass


def pack(meta: dict, body: bytes) -> bytes:
    """Blob layout: one JSON line of metadata, then the raw body (json.dumps never emits a newline)."""
    return json.dumps(meta, sort_keys=True).encode() + b"\n" + body


def unpack(blob: bytes) -> tuple[dict, bytes]:
    meta, _, body = blob.partition(b"\n")
    return json.loads(meta), body


class RecordingTransport:
    """Wraps a real transport and records every attempt; the response body reaches the client live."""

    def __init__(self, inner: Any, recorder: Recorder) -> None:
        self._inner = inner
        self._rec = recorder

    def handle_request(self, request: Any) -> Any:
        request.read()
        call = _Call(self._rec, request)
        try:
            with beneath():
                response = self._inner.handle_request(request)
        except Exception as exc:
            call.finish(exc=exc)
            raise
        return call.teed(response, sync=True)

    async def handle_async_request(self, request: Any) -> Any:
        await request.aread()
        call = _Call(self._rec, request)
        try:
            with beneath():
                response = await self._inner.handle_async_request(request)
        except Exception as exc:
            call.finish(exc=exc)
            raise
        return call.teed(response, sync=False)

    # A client given this transport directly opens and closes it like any other.
    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        self._inner.__exit__(*exc)

    def close(self):
        self._inner.close()

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self._inner.__aexit__(*exc)

    async def aclose(self):
        await self._inner.aclose()


class _Call:
    """One request attempt; its event is written once, when the body ends, fails or is closed early."""

    def __init__(self, recorder: Recorder, request: Any) -> None:
        self._rec, self._request, self._done = recorder, request, False
        self._arrival, self._started = recorder.tick(), _real_time()
        self._identity = call_id(recorder.site_counts)
        self._rng = rng_fingerprint() if recorder.rng_seeded else None

    def teed(self, response: Any, sync: bool) -> Any:
        # Never buffer: an SSE or long-poll body may never end, so the client reads it live while we copy it.
        package = importlib.import_module(type(response).__module__.split(".")[0])
        base = package.SyncByteStream if sync else package.AsyncByteStream
        stream = _tee_class(base, sync)(response.stream, lambda parts, exc, early: self.finish(response, parts, exc, early))
        return type(response)(response.status_code, headers=response.headers, stream=stream, extensions=response.extensions)

    def finish(
        self, response: Any = None, parts: ChunkRecorder | None = None, exc: BaseException | None = None, early: bool = False
    ) -> None:
        if self._done:
            return
        self._done = True
        rec, request = self._rec, self._request
        parts = parts or ChunkRecorder()
        body = parts.body
        url = _redacted_url(request.url)
        kept = [(k.lower(), v) for k, v in request.headers.multi_items() if k.lower() in _KEEP_REQUEST_HEADERS]
        request_blob = rec.blobs.put(pack({"method": request.method, "url": url, "headers": kept}, request.content))
        response_blob, error = None, None
        if response is not None:
            headers = [(k.lower(), v) for k, v in response.headers.multi_items() if k.lower() not in _DROP_RESPONSE_HEADERS]
            # error responses keep their body too: SDKs build their exception from it
            response_blob = rec.blobs.put(pack({"status": response.status_code, "headers": headers}, body))
        if exc is not None:
            status = response.status_code if response is not None else None
            error = ErrorInfo(type=type(exc).__name__, message=str(exc), status=status, headers={})
        elif response.status_code >= 400:
            error = ErrorInfo(
                type="HTTPStatusError", message=response.reason_phrase, status=response.status_code, headers=dict(headers)
            )
        rec.journal.append(
            Event(
                seq=rec.next_seq(),
                arrival_index=self._arrival,
                completion_index=rec.tick(),
                call_id=self._identity,
                kind="LLM" if request.url.host in LLM_HOSTS else "TOOL",
                outcome="ok" if error is None else "exception",
                request_hash=request_hash(request.method, url, request.content),
                request_blob=request_blob,
                response_blob=response_blob,
                error=error,
                chunks=parts.chunks(cut_short=early and exc is None),
                terminated_early=early and exc is None,
                started_at=self._started,
                ended_at=_real_time(),
                task_id=current_task_name(),
                parent_task_id=parent_task_name(),
                provenance="transport",
                rng_state=self._rng,
            )
        )


@functools.cache
def _tee_class(base: type, sync: bool) -> type:
    """A byte stream of the response's own httpx package that passes chunks through and keeps a copy."""

    class Tee(base):
        def __init__(self, inner: Any, done: Any) -> None:
            self._inner, self._done, self._parts, self._finished = inner, done, ChunkRecorder(), False

        def _finish(self, exc: BaseException | None = None, early: bool = False) -> None:
            if not self._finished:
                self._finished = True
                self._done(self._parts, exc, early)

    if sync:

        def __iter__(self):
            chunks = iter(self._inner)
            while True:
                try:
                    self._parts.waiting()
                    with beneath():
                        chunk = next(chunks)
                except StopIteration:
                    break
                except Exception as exc:
                    self._finish(exc=exc)
                    raise
                self._parts.add(chunk)
                yield chunk
            self._finish()

        def close(self):
            try:
                if hasattr(self._inner, "close"):
                    self._inner.close()
            finally:
                self._finish(early=True)  # no-op if the body already ended

        Tee.__iter__, Tee.close = __iter__, close
    else:

        async def __aiter__(self):
            chunks = self._inner.__aiter__()
            while True:
                try:
                    self._parts.waiting()
                    with beneath():
                        chunk = await chunks.__anext__()
                except StopAsyncIteration:
                    break
                except Exception as exc:
                    self._finish(exc=exc)
                    raise
                self._parts.add(chunk)
                yield chunk
            self._finish()

        async def aclose(self):
            try:
                if hasattr(self._inner, "aclose"):
                    await self._inner.aclose()
            finally:
                self._finish(early=True)

        Tee.__aiter__, Tee.aclose = __aiter__, aclose
    return Tee


class ReplayingTransport:
    """Serves recorded responses; never opens a connection (spec §6.1b)."""

    def __init__(self, recorder: Recorder) -> None:
        self._rec = recorder

    def handle_request(self, request: Any) -> Any:
        request.read()
        return self._serve(request, sync=True)

    async def handle_async_request(self, request: Any) -> Any:
        await request.aread()
        return self._serve(request, sync=False)

    def _serve(self, request: Any, sync: bool) -> Any:
        url = _redacted_url(request.url)
        identity = call_id(self._rec.site_counts)
        observed = ({"method": request.method, "url": url}, request.content)
        event = matcher(self._rec, "transport").take(
            identity, request_hash(request.method, url, request.content), observed, f"{request.method} {url}"
        )
        package = importlib.import_module(type(request).__module__.split(".")[0])
        failure = None
        if event.error is not None and event.error.type != "HTTPStatusError":
            failure = _recorded_exception(package, event.error, request)
        if event.response_blob is None:
            raise failure
        meta, body = unpack(self._rec.blobs.get(event.response_blob))
        chunks = event.chunks if event.chunks is not None else (Chunk(delta_us=0, size=len(body)),)
        overrun = None
        if event.terminated_early:
            # the recording holds only what the original consumer read; ending the stream there would be a lie
            def overrun() -> None:
                self._rec.diverge(
                    "unmatched_request", event.call_id, identity,
                    f"the recorded consumer stopped reading this stream after {len(chunks)} chunk(s) "
                    f"({len(body)} bytes); this replay read further, past what was recorded",
                )
        # a stream, not preloaded content: raw reads work, and a recorded mid-body failure is re-raised mid-body
        base = package.SyncByteStream if sync else package.AsyncByteStream
        stream = _recorded_body_class(base, sync)(body, chunks, failure, overrun, self._rec.faithful_timing)
        return package.Response(meta["status"], headers=meta["headers"], stream=stream)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def close(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def aclose(self):
        pass


class _Matcher:
    """call_id first (survives a moved or reordered call site within a function); request_hash validates it;
    FIFO by hash for calls with no structural match. A changed body, timestamps included, is request_changed.
    One per provenance: transport events are HTTP attempts, wrap events are SDK method calls."""

    def __init__(self, recorder: Recorder, provenance: str) -> None:
        self._rec = recorder
        events = [
            e for e in recorder.journal.events() if e.provenance == provenance and e.kind not in ("TIME", "RAND")
        ]
        self._by_id = {e.call_id: e for e in events}
        self._by_hash: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        for e in events:
            self._by_hash[e.request_hash].append(e)
        self._served_to: dict[int, str] = {}  # seq -> call_id it was served to
        self._lock = threading.Lock()  # sync clients may replay from worker threads

    def take(self, identity: str, observed_hash: str, observed: tuple[dict, bytes], description: str) -> Event:
        """observed: the request as (meta, body), in the request blob's layout, for a field-level diff."""
        if self._rec.halted is not None:
            raise ReplayMiss(self._rec.halted)
        with self._lock:
            consumed = self._rec.consumed
            event = self._by_id.get(identity)
            if event is not None and event.seq in consumed:
                # never fall back again: that would hand this call yet another call's response
                self.miss(
                    "unmatched_request", event.call_id, identity,
                    f"the recording of {identity} was already served to {self._served_to[event.seq]} by request-hash "
                    "fallback; the agent added or reordered a call before this one",
                )
            if event is not None:
                if event.request_hash != observed_hash:
                    recorded = unpack(self._rec.blobs.get(event.request_blob))
                    self.miss("request_changed", event.call_id, identity, diff_requests(recorded, observed))
                return self._consume(event, identity)
            queue = self._by_hash.get(observed_hash, collections.deque())
            while queue and queue[0].seq in consumed:
                queue.popleft()
            if queue:
                return self._consume(queue.popleft(), identity)
            self.miss(
                "unmatched_request", None, identity,
                f"no recorded request matches {description} (call_id {identity}); the agent made a call the "
                "recording does not have",
            )

    def _consume(self, event: Event, identity: str) -> Event:
        self._rec.consumed.add(event.seq)
        self._served_to[event.seq] = identity
        if self._rec.rng_seeded and event.rng_state is not None and event.rng_state != rng_fingerprint():
            self.miss(
                "rng_drift", event.call_id, identity,
                "the global random number generator was drawn a different number of times before this call than "
                "while recording (code that draws random numbers in only one of the runs, e.g. tracing that is on "
                "in one run only); every later random value would differ",
            )
        return event

    def miss(self, kind: str, recorded: str | None, observed: str, detail: str) -> None:
        self._rec.diverge(kind, recorded, observed, detail)


@functools.cache
def _recorded_body_class(base: type, sync: bool) -> type:
    """A replayed body in the client's own httpx package: the recorded bytes, then any recorded failure."""

    class RecordedBody(base):
        def __init__(
            self, body: bytes, chunks: tuple[Chunk, ...], failure: Exception | None, overrun: Any, faithful: bool = False
        ) -> None:
            self._body, self._chunks, self._failure, self._overrun = body, chunks, failure, overrun
            self._faithful = faithful

        def _after_last_part(self) -> None:
            if self._failure is not None:
                raise self._failure
            if self._overrun is not None:
                self._overrun()

    if sync:

        def __iter__(self):
            # through the shared streaming helpers, so replay timing options reach every client
            yield from (part for part in iter_chunks(self._body, self._chunks, self._faithful) if part)
            self._after_last_part()

        RecordedBody.__iter__ = __iter__
    else:

        async def __aiter__(self):
            async for part in replay_stream(self._body, self._chunks, self._faithful):
                if part:
                    yield part
            self._after_last_part()

        RecordedBody.__aiter__ = __aiter__
    return RecordedBody


_matcher_lock = threading.Lock()


def matcher(recorder: Recorder, provenance: str) -> _Matcher:
    with _matcher_lock:
        matchers = recorder.__dict__.setdefault("_matchers", {})
        if provenance not in matchers:
            matchers[provenance] = _Matcher(recorder, provenance)
        return matchers[provenance]


def _recorded_exception(package: Any, error: ErrorInfo, request: Any) -> Exception:
    cls = getattr(package, error.type, None)
    if isinstance(cls, type) and issubclass(cls, package.RequestError):
        return cls(error.message, request=request)
    # shortcut: a non-httpx exception from a custom transport replays as TransportError; reproduce it exactly if needed
    return package.TransportError(f"{error.type}: {error.message}", request=request)


def _redacted_url(url: Any) -> str:
    for name in {k for k in url.params.keys() if any(f in k.lower() for f in _SECRET_FRAGMENTS)}:
        url = url.copy_set_param(name, "REDACTED")
    if url.userinfo:
        url = url.copy_with(userinfo=b"")
    return str(url)


_patched: dict[type, Any] = {}


def _client_classes() -> list[tuple[str, type]]:
    found = []
    for package in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(package)
        except ImportError:
            continue
        found += [(package, module.Client), (package, module.AsyncClient)]
    return found


def install() -> None:
    """Route every httpx/httpx2 client's requests through the active recorder."""
    if _patched:
        return
    classes = _client_classes()
    for package, cls in classes:  # check every patch point before touching any
        if "_transport_for_url" not in cls.__dict__:
            raise UnsupportedLibraryVersion(
                f"{package} {importlib.metadata.version(package)}: {cls.__name__}._transport_for_url not found; "
                "agentreplay cannot intercept this version"
            )
    for _, cls in classes:
        original = cls.__dict__["_transport_for_url"]
        _patched[cls] = original
        cls._transport_for_url = _wrap(original)


def uninstall() -> None:
    for cls, original in _patched.items():
        cls._transport_for_url = original
    _patched.clear()


def _wrap(original):
    def _transport_for_url(self, url):
        transport = original(self, url)
        recorder = active()
        if recorder is None or is_beneath():  # a wrapped call's own HTTP is its inner work, not an event
            return transport
        if recorder.mode == "replay":
            return ReplayingTransport(recorder)  # the real transport is never used on replay
        return RecordingTransport(transport, recorder)

    return _transport_for_url
