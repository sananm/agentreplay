"""Explicit wrapping, the escape hatch (spec §5.3): `rec.wrap(client)` journals a client's awaited methods,
`@agentreplay.tool` journals a function. Both sit above the SDK's retries: one event per call, not per attempt.

Results are stored as JSON, never pickle (journals are committed and shared): JSON values that survive a
round trip unchanged, or pydantic models as their type name and model_dump(mode="json"). Replay rebuilds a
model only if its module is already imported, so a journal can never trigger an import.

Not covered: synchronous client methods (they run for real, also on replay), `async with` on a wrapped
client, and results that are streams.
"""

from __future__ import annotations

import builtins
import functools
import inspect
import json
import sys
import time
import warnings
from typing import Any

from agentreplay.context import Recorder, active, beneath, current_task_name, parent_task_name, rng_fingerprint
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
        if not inspect.isawaitable(result):  # builders such as with_options(): local, not a boundary
            return result if isinstance(result, _PLAIN) else Proxy(result, path + "()")
        if call is None:
            return result
        if call.replaying:
            if inspect.iscoroutine(result):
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

    @classmethod
    def start(cls, kind: str, name: str, args: tuple, kwargs: dict) -> _Call | None:
        recorder = active()
        if recorder is None:
            return None
        return cls(recorder, kind, name, args, kwargs)

    def __init__(self, recorder: Recorder, kind: str, name: str, args: tuple, kwargs: dict) -> None:
        self._rec, self._kind, self._name = recorder, kind, name
        self.replaying = recorder.mode == "replay"
        self._identity = call_id(recorder.site_counts)
        # shortcut: arguments JSON cannot hold are keyed by repr, so one holding an id() reads as changed on replay
        self._body = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=_argument).encode()
        self._hash = request_hash(name, "", self._body)
        if not self.replaying:
            self._arrival, self._started = recorder.tick(), _real_time()
            self._rng = rng_fingerprint() if recorder.rng_seeded else None
            self._beneath = beneath()

    def serve(self) -> Any:
        observed = ({"method": self._name, "url": ""}, self._body)
        event = matcher(self._rec, "wrap").take(self._identity, self._hash, observed, f"{self._name}(...)")
        if event.error is not None:
            raise _rebuilt_error(event.error)
        return _decode(json.loads(unpack(self._rec.blobs.get(event.response_blob))[1]))

    # Recording: the call's own work (HTTP, clock, randomness) runs beneath the boundary, unjournaled.
    def __enter__(self) -> _Call:
        self._beneath.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self._beneath.__exit__(exc_type, exc, tb)
        if isinstance(exc, Exception) and not isinstance(exc, UnserializableResult):
            error = ErrorInfo(
                type=f"{type(exc).__module__}:{type(exc).__qualname__}", message=str(exc),
                status=getattr(exc, "status_code", None), headers={},
            )
            self._append(None, error)

    def done(self, result: Any) -> Any:
        encoded = _encode(result, self._name)
        self._append(self._rec.blobs.put(pack({}, json.dumps(encoded).encode())), None)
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
                parent_task_id=parent_task_name(), provenance="wrap", rng_state=self._rng,
            )
        )


def _argument(value: Any) -> Any:
    if _is_model(value):
        return value.model_dump(mode="json")
    return repr(value)


def _is_model(value: Any) -> bool:
    return hasattr(type(value), "model_validate") and hasattr(value, "model_dump")


def _encode(value: Any, name: str) -> dict:
    if _is_model(value):
        cls = type(value)
        return {"model": f"{cls.__module__}:{cls.__qualname__}", "data": value.model_dump(mode="json")}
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


def _loaded_class(qualified: str, what: str) -> Any:
    module_name, _, qualname = qualified.partition(":")
    module = sys.modules.get(module_name)
    if module is None:  # never import what a journal names
        raise UntrustedResultType(
            f"the recorded {what} type {qualified} is from a module this process has not imported; import it "
            "before replaying"
        )
    cls = functools.reduce(getattr, qualname.split("."), module)
    if not (isinstance(cls, type) and hasattr(cls, "model_validate")):
        raise UntrustedResultType(f"the recorded {what} type {qualified} is not a pydantic model")
    return cls


def _rebuilt_error(error: ErrorInfo) -> BaseException:
    module_name, _, qualname = error.type.partition(":")
    module = builtins if module_name == "builtins" else sys.modules.get(module_name)
    try:
        cls = functools.reduce(getattr, qualname.split("."), module)
        if isinstance(cls, type) and issubclass(cls, Exception):
            return cls(error.message)
    except (AttributeError, TypeError):
        pass
    return RecordedError(f"{error.type}: {error.message}")


def warn_if_retries_opaque(recorder: Recorder) -> None:
    events = [e for e in recorder.journal.events() if e.provenance == "wrap" and e.kind == "LLM"]
    wrapped = sorted({unpack(recorder.blobs.get(e.request_blob))[0]["method"] for e in events})
    if wrapped:
        warnings.warn(
            f"this journal recorded {', '.join(wrapped)} through rec.wrap(), above the SDK's retries: each call is "
            "one event, so retries, backoff and transient errors inside it are not replayed",
            RetryFidelityUnavailable, stacklevel=4,
        )
