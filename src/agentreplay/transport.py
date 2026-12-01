"""httpx/httpx2 transport interception: one journal event per request attempt (spec §5.4)."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import json
import time
from typing import Any

from agentreplay.context import Recorder, active, beneath
from agentreplay.events import ErrorInfo, Event
from agentreplay.identity import call_id, request_hash

_real_time = time.time  # boundary timestamps read the real clock, never a patched one

LLM_HOSTS = frozenset({"api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com"})
# Journals are committed and shared: only these request headers are ever persisted.
_KEEP_REQUEST_HEADERS = frozenset({"content-type", "accept", "openai-beta", "anthropic-version", "anthropic-beta"})
_SECRET_PARAMS = frozenset({"key", "api_key", "apikey", "token", "access_token", "sig"})
# set-cookie is a credential; the other three describe the wire form of a body we store decoded
_DROP_RESPONSE_HEADERS = frozenset({"set-cookie", "content-encoding", "content-length", "transfer-encoding"})


class UnsupportedLibraryVersion(Exception):
    pass


def pack(meta: dict, body: bytes) -> bytes:
    """Blob layout: one JSON line of metadata, then the raw body (json.dumps never emits a newline)."""
    return json.dumps(meta, sort_keys=True).encode() + b"\n" + body


def unpack(blob: bytes) -> tuple[dict, bytes]:
    meta, _, body = blob.partition(b"\n")
    return json.loads(meta), body


class RecordingTransport:
    """Wraps a real transport, records every attempt, and returns the response unchanged."""

    def __init__(self, inner: Any, recorder: Recorder) -> None:
        self._inner = inner
        self._rec = recorder

    def handle_request(self, request: Any) -> Any:
        request.read()
        arrival, started, identity = self._rec.tick(), _real_time(), call_id(self._rec.site_counts)
        try:
            with beneath():
                response = self._inner.handle_request(request)
                body = response.read()
        except Exception as exc:
            self._record(request, arrival, started, identity, exc=exc)
            raise
        return self._record(request, arrival, started, identity, response=response, body=body)

    async def handle_async_request(self, request: Any) -> Any:
        await request.aread()
        arrival, started, identity = self._rec.tick(), _real_time(), call_id(self._rec.site_counts)
        try:
            with beneath():
                response = await self._inner.handle_async_request(request)
                body = await response.aread()
        except Exception as exc:
            self._record(request, arrival, started, identity, exc=exc)
            raise
        return self._record(request, arrival, started, identity, response=response, body=body)

    def _record(self, request, arrival, started, identity, response=None, body=b"", exc=None):
        url = _redacted_url(request.url)
        kept = [(k.lower(), v) for k, v in request.headers.multi_items() if k.lower() in _KEEP_REQUEST_HEADERS]
        request_blob = self._rec.blobs.put(pack({"method": request.method, "url": url, "headers": kept}, request.content))
        response_blob, error = None, None
        if exc is not None:
            error = ErrorInfo(type=type(exc).__name__, message=str(exc), status=None, headers={})
        else:
            headers = [(k.lower(), v) for k, v in response.headers.multi_items() if k.lower() not in _DROP_RESPONSE_HEADERS]
            # error responses keep their body too: SDKs build their exception from it
            response_blob = self._rec.blobs.put(pack({"status": response.status_code, "headers": headers}, body))
            if response.status_code >= 400:
                error = ErrorInfo(
                    type="HTTPStatusError", message=response.reason_phrase, status=response.status_code, headers=dict(headers)
                )
        self._rec.journal.append(
            Event(
                seq=self._rec.next_seq(),
                arrival_index=arrival,
                completion_index=self._rec.tick(),
                call_id=identity,
                kind="LLM" if request.url.host in LLM_HOSTS else "TOOL",
                outcome="ok" if error is None else "exception",
                request_hash=request_hash(request.method, url, request.content),
                request_blob=request_blob,
                response_blob=response_blob,
                error=error,
                chunks=None,  # shortcut: streamed bodies are buffered whole; per-chunk capture comes with streaming support
                terminated_early=False,
                started_at=started,
                ended_at=_real_time(),
                task_id=_task_name(),
                parent_task_id=None,  # asyncio does not record a task's parent; needs a task factory
                provenance="transport",
            )
        )
        if response is None:
            return None
        # the client gets exactly what replay will serve: the decoded body under the stored headers
        return type(response)(response.status_code, headers=headers, content=body, extensions=response.extensions)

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


def _redacted_url(url: Any) -> str:
    for name in {k for k in url.params.keys() if k.lower() in _SECRET_PARAMS}:
        url = url.copy_set_param(name, "REDACTED")
    if url.userinfo:
        url = url.copy_with(userinfo=b"")
    return str(url)


def _task_name() -> str | None:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # sync client, no running loop
        return None
    return task.get_name() if task is not None else None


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
        if recorder is None or recorder.mode != "record":
            return transport
        return RecordingTransport(transport, recorder)

    return _transport_for_url
