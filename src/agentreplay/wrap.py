"""Explicit wrapping, the escape hatch (spec §5.3): `rec.wrap(client)` journals a client's awaited methods,
`@agentreplay.tool` journals a function. Both sit above the SDK's retries: one event per call, not per attempt.

Results are stored as JSON, never pickle (journals are committed and shared): JSON values that survive a
round trip unchanged, or pydantic models as their type name and model_dump(mode="json"). Replay rebuilds a
model only if its module is already imported, so a journal can never trigger an import.

A call is a boundary when it returns a coroutine. Other results pass through: synchronous methods and
awaitable paginators are then recorded by the transport underneath, and pydantic results come back
unwrapped; any other object (a builder's client, say) comes back wrapped so its own calls are journaled.

Not covered: `async with` on a wrapped client, streamed results, pydantic private attributes (such as
openai's _request_id), a CancelledError inside a call (no event is written).
"""

from __future__ import annotations

import functools
import inspect
import json
import sys
import time
import types
import warnings
from typing import Any

from agentreplay.context import (
    Recorder, active, beneath, current_task_name, is_beneath, parent_task_name, rng_fingerprint,
)
from agentreplay.events import ErrorInfo, Event
from agentreplay.identity import call_id, request_hash
from agentreplay.transport import matcher, pack, unpack

_real_time = time.time
_PLAIN = (str, int, float, bool, type(None), bytes, list, tuple, dict, set, frozenset)


class UnserializableResult(Exception):
    pass


class UntrustedResultType(Exception):
    pass


class RecordedError(Exception):
    """A recorded exception whose type cannot be rebuilt from its message alone (e.g. an SDK's status error)."""


class RetryFidelityUnavailable(UserWarning):
    pass


def tool(fn: Any) -> Any:
    """Journal calls to fn. Applicable at import time: the recorder is looked up when fn is called."""
    name = f"{fn.__module__}:{fn.__qualname__}"
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_tool(*args: Any, **kwargs: Any) -> Any:
            call = _Call.start("TOOL", name, args, kwargs)
            if call is None:
                return await fn(*args, **kwargs)
            if call.replaying:
                return call.serve()
            with call:
                return call.done(await fn(*args, **kwargs))

        return async_tool

    @functools.wraps(fn)
    def sync_tool(*args: Any, **kwargs: Any) -> Any:
        call = _Call.start("TOOL", name, args, kwargs)
        if call is None:
            return fn(*args, **kwargs)
        if call.replaying:
            return call.serve()
        with call:
            return call.done(fn(*args, **kwargs))

    return sync_tool


class Proxy:
    """Attributes come back wrapped; a method call that returns an awaitable becomes one journaled call."""

    def __init__(self, target: Any, path: str) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._target, name)
        path = f"{self._path}.{name}"
        if callable(value):
            return _method(value, path)
        return value if isinstance(value, _PLAIN) else Proxy(value, path)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._target, name, value)


def _method(fn: Any, path: str) -> Any:
    @functools.wraps(fn)
    def method(*args: Any, **kwargs: Any) -> Any:
        call = _Call.start("LLM", path, args, kwargs)
        result = fn(*args, **kwargs)  # an `async def` method has not run yet: it starts when awaited
        if not inspect.iscoroutine(result):
            plain = isinstance(result, _PLAIN) or _is_model(result) or inspect.isawaitable(result)
            return result if plain else Proxy(result, path + "()")
        if call is None:
            return result
        if call.replaying:
            result.close()
            return _served(call)
        return _recorded(call, result)

    return method


async def _served(call: _Call) -> Any:
    return call.serve()


async def _recorded(call: _Call, awaitable: Any) -> Any:
    with call:
        return call.done(await awaitable)


class _Call:
    """One wrapped call: started where the user called it, journaled when it resolves."""

    provenance = "wrap"

    @classmethod
    def start(cls, kind: str, name: str, args: tuple, kwargs: dict) -> _Call | None:
        recorder = active()
        if recorder is None or is_beneath():  # a boundary inside another is that boundary's inner work
            return None
        return cls(recorder, kind, name, args, kwargs)

    def __init__(self, recorder: Recorder, kind: str, name: str, args: tuple, kwargs: dict) -> None:
        self._rec, self._kind, self._name = recorder, kind, name
        self.replaying = recorder.mode == "replay"
        self._body = _request_body(args, kwargs)
        self._hash = request_hash(name, "", self._body)
        self._identity = self.identify()

    def identify(self) -> str:
        return call_id(self._rec.site_counts)

    def serve(self) -> Any:  # at await time, where recording took its RNG fingerprint
        observed = ({"method": self._name, "url": ""}, self._body)
        event = matcher(self._rec, self.provenance).take(self._identity, self._hash, observed, f"{self._name}(...)")
        try:
            if event.error is not None:
                raise self.raised(event)
            return self.decoded(*unpack(self._rec.blobs.get(event.response_blob)))
        except UntrustedResultType as exc:
            self._rec.refused.append(exc)  # raised again when replay() ends, even if the agent catches it
            raise

    def raised(self, event: Event) -> BaseException:
        return _rebuilt_error(event.error)

    def encoded(self, result: Any) -> tuple[dict, bytes]:
        return {}, json.dumps(_encode(result, self._name)).encode()

    def decoded(self, meta: dict, body: bytes) -> Any:
        return _decode(json.loads(body))

    # Recording: the call's own work (HTTP, clock, randomness) runs beneath the boundary, unjournaled.
    def __enter__(self) -> _Call:
        self._arrival, self._started = self._rec.tick(), _real_time()
        self._rng = rng_fingerprint() if self._rec.rng_seeded else None
        self._beneath = beneath()
        self._beneath.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self._beneath.__exit__(exc_type, exc, tb)
        if isinstance(exc, Exception) and not isinstance(exc, UnserializableResult):
            self._append(*self.failed(exc))

    def failed(self, exc: Exception) -> tuple[str | None, ErrorInfo]:
        error = ErrorInfo(
            type=f"{type(exc).__module__}:{type(exc).__qualname__}", message=str(exc),
            status=getattr(exc, "status_code", None), headers={},
        )
        return None, error

    def done(self, result: Any) -> Any:
        try:
            encoded = self.encoded(result)
        except UnserializableResult as exc:
            self._rec.refused.append(exc)  # raised again when record() ends, even if the agent catches it
            raise
        self._append(self._rec.blobs.put(pack(*encoded)), None)
        return result

    def _append(self, response_blob: str | None, error: ErrorInfo | None) -> None:
        rec = self._rec
        rec.journal.append(
            Event(
                seq=rec.next_seq(), arrival_index=self._arrival, completion_index=rec.tick(),
                call_id=self._identity, kind=self._kind, outcome="ok" if error is None else "exception",
                request_hash=self._hash,
                request_blob=rec.blobs.put(pack({"method": self._name, "url": ""}, self._body)),
                response_blob=response_blob, error=error, chunks=None, terminated_early=False,
                started_at=self._started, ended_at=_real_time(), task_id=current_task_name(),
                parent_task_id=parent_task_name(), provenance=self.provenance, rng_state=self._rng,
            )
        )


def _request_body(args: tuple, kwargs: dict) -> bytes:
    request = {"args": args, "kwargs": kwargs}
    try:
        return json.dumps(request, sort_keys=True, default=_argument).encode()
    except TypeError:  # mixed key types cannot be sorted; insertion order is still the code's own
        return json.dumps(request, default=_argument).encode()


def _argument(value: Any) -> Any:
    if _is_model(value):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(map(repr, value))  # iteration order depends on PYTHONHASHSEED
    # shortcut: other objects are keyed by repr, so one holding an id() reads as changed on replay
    return repr(value)


def _is_model(value: Any) -> bool:
    return hasattr(type(value), "model_validate") and hasattr(value, "model_dump")


def _encode(value: Any, name: str) -> dict:
    if _is_model(value):
        cls = type(value)
        qualified = f"{cls.__module__}:{cls.__qualname__}"
        if _lookup(qualified) is not cls:  # e.g. a parametrized generic, AsyncPage[Model]
            raise UnserializableResult(
                f"{name} returned a {cls.__qualname__}, which replay could not find by name in {cls.__module__}"
            )
        # only the fields that were set, so a replayed model dumps (and is sent back) exactly as recorded
        return {"model": qualified, "data": value.model_dump(mode="json", exclude_unset=True)}
    try:
        survives = json.loads(json.dumps(value)) == value and _same_types(value, json.loads(json.dumps(value)))
    except (TypeError, ValueError):
        survives = False
    if not survives:
        raise UnserializableResult(
            f"{name} returned a {type(value).__qualname__}, which a journal cannot store faithfully; return JSON "
            "values (dict, list, str, int, float, bool, None) or a pydantic model"
        )
    return {"json": value}


def _same_types(a: Any, b: Any) -> bool:
    # a str/int subclass (an Enum, say) compares equal to the plain value json gives back
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return all(_same_types(k, k2) and _same_types(a[k], b[k2]) for k, k2 in zip(a, b))
    if isinstance(a, list):
        return all(_same_types(x, y) for x, y in zip(a, b))
    return True


def _decode(stored: dict) -> Any:
    if "json" in stored:
        return stored["json"]
    return _loaded_class(stored["model"], "result").model_validate(stored["data"])


def _lookup(qualified: str) -> Any:
    """The object a journal names, found only in already-imported modules and only through their own
    namespaces: never getattr, which can run a module __getattr__, a property or a lazy import."""
    module_name, _, qualname = qualified.partition(":")
    found = sys.modules.get(module_name)
    for part in qualname.split("."):
        if found is None:
            return None
        # type(), not isinstance(): a lazy proxy's __class__ property would load it
        found = vars(found).get(part) if issubclass(type(found), (type, types.ModuleType)) else None
    return found


def _loaded_class(qualified: str, what: str) -> Any:
    if qualified.partition(":")[0] not in sys.modules:  # never import what a journal names
        raise UntrustedResultType(
            f"the recorded {what} type {qualified} is from a module this process has not imported; import it "
            "before replaying"
        )
    cls = _lookup(qualified)
    if not (issubclass(type(cls), type) and hasattr(cls, "model_validate")):
        raise UntrustedResultType(f"the recorded {what} type {qualified} is not a pydantic model in that module")
    return cls


def _rebuilt_error(error: ErrorInfo) -> BaseException:
    cls = _lookup(error.type)
    if not (issubclass(type(cls), type) and issubclass(cls, Exception)):
        return RecordedError(f"{error.type}: {error.message}")
    try:
        return cls(error.message)
    except TypeError:
        # SDK errors take a response and body: rebuild without __init__, so `except RateLimitError` still
        # catches it; only the message and status survive the journal
        exc = cls.__new__(cls)
        exc.args = (error.message,)
        for attribute, value in (("message", error.message), ("status_code", error.status)):
            try:
                setattr(exc, attribute, value)
            except AttributeError:
                pass
        return exc


def warn_if_retries_opaque(recorder: Recorder) -> None:
    events = [e for e in recorder.journal.events() if e.provenance == "wrap" and e.kind == "LLM"]
    wrapped = sorted({unpack(recorder.blobs.get(e.request_blob))[0]["method"] for e in events})
    if wrapped:
        warnings.warn(
            f"this journal recorded {', '.join(wrapped)} through rec.wrap(), above the SDK's retries: each call is "
            "one event, so retries, backoff and transient errors inside it are not replayed",
            RetryFidelityUnavailable, stacklevel=4,
        )
