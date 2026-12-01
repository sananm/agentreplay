"""The virtual clock for single-task journals (spec §6.5).

Recording journals every clock read the agent makes as a TIME event, value inline. Replay serves those values
back in order, checking each read comes from the same code; sleeps return at once. Reads made beneath a
boundary (inside the HTTP stack or a tool body) always use the real clock and are never journaled.
"""

from __future__ import annotations

import asyncio
import asyncio.base_events
import collections
import datetime
import json
import sys
import threading
import time
from typing import Any

from agentreplay.context import Recorder, active, current_task_name, is_beneath
from agentreplay.divergence import ReplayMiss
from agentreplay.events import Event
from agentreplay.identity import call_id, request_hash

_real_time = time.time
_real_monotonic = time.monotonic
_real_sleep = time.sleep
_real_asyncio_sleep = asyncio.sleep
_real_datetime = datetime.datetime
_real_loop_time = asyncio.base_events.BaseEventLoop.time

# Modules whose timing belongs to the runtime, not the agent: their early bindings stay real.
_SKIP_PREFIXES = ("asyncio", "anyio", "httpcore", "httpx", "agentreplay", "_pytest", "pytest")


class ConcurrentJournalRefused(Exception):
    pass


def _read(name: str, real: Any) -> Any:
    recorder = active()
    if recorder is None or is_beneath():
        return real()
    if recorder.mode == "record":
        value = real()
        _journal_read(recorder, name, value)
        return value
    return _serve(recorder, name)


def _journal_read(recorder: Recorder, name: str, value: float) -> None:
    arrival, identity = recorder.tick(), call_id(recorder.site_counts)
    now = _real_time()
    recorder.journal.append(
        Event(
            seq=recorder.next_seq(), arrival_index=arrival, completion_index=recorder.tick(), call_id=identity,
            kind="TIME", outcome="ok", request_hash=request_hash("TIME", name, b""), request_blob=None,
            response_blob=None, error=None, chunks=None, terminated_early=False, started_at=now, ended_at=now,
            task_id=current_task_name(), parent_task_id=None, provenance="transport",
            value=json.dumps({"fn": name, "value": value}),
        )
    )


class _Reads:
    """The recorded clock reads of one replay, served strictly in order."""

    def __init__(self, recorder: Recorder) -> None:
        self.queue = collections.deque(e for e in recorder.journal.events() if e.kind == "TIME")
        self.lock = threading.Lock()


_reads_lock = threading.Lock()


def _serve(recorder: Recorder, name: str) -> float:
    if recorder.halted is not None:
        raise ReplayMiss(recorder.halted)
    identity = call_id(recorder.site_counts)
    with _reads_lock:
        reads = getattr(recorder, "_clock_reads", None)
        if reads is None:
            reads = recorder._clock_reads = _Reads(recorder)
    with reads.lock:
        if not reads.queue:
            recorder.diverge(
                "unmatched_request", None, identity,
                f"the agent read the clock ({name}) more times than the recording did",
            )
        event = reads.queue[0]
        recorded = json.loads(event.value)
        if event.call_id != identity or recorded["fn"] != name:
            # serving it anyway would shift every later reading onto the wrong caller
            recorder.diverge(
                "request_changed", event.call_id, identity,
                f"clock reads changed order: the recording has {recorded['fn']} at {event.call_id}, "
                f"this replay reads {name} at {identity}",
            )
        reads.queue.popleft()
        recorder.consumed.add(event.seq)
        return recorded["value"]


def _is_replaying() -> bool:
    recorder = active()
    return recorder is not None and recorder.mode == "replay" and not is_beneath()


def _time() -> float:
    return _read("time.time", _real_time)


def _monotonic() -> float:
    return _read("time.monotonic", _real_monotonic)


def _sleep(seconds: float) -> None:
    if not _is_replaying():
        _real_sleep(seconds)


async def _asyncio_sleep(delay: float, result: Any = None) -> Any:
    # replay still yields to the loop once, so other tasks run as they would have
    return await _real_asyncio_sleep(0 if _is_replaying() else delay, result)


class _DatetimeMeta(type(_real_datetime)):
    def __instancecheck__(cls, obj: object) -> bool:
        return isinstance(obj, _real_datetime)  # real datetimes still count as datetime.datetime

    def __subclasscheck__(cls, sub: type) -> bool:
        return issubclass(sub, _real_datetime)


class _Datetime(_real_datetime, metaclass=_DatetimeMeta):
    """datetime.datetime whose now()/utcnow() read the patched time.time, so they are journaled and served."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return _real_datetime.fromtimestamp(time.time(), tz)

    @classmethod
    def utcnow(cls) -> datetime.datetime:
        return _real_datetime.fromtimestamp(time.time(), datetime.timezone.utc).replace(tzinfo=None)


_REPLACEMENTS = {
    _real_time: _time,
    _real_monotonic: _monotonic,
    _real_sleep: _sleep,
    _real_asyncio_sleep: _asyncio_sleep,
    _real_datetime: _Datetime,
}
_installed: list[tuple[Any, str, Any]] = []  # (owner, attribute, original) to restore


def _check_sequential(recorder: Recorder) -> None:
    latest = -1
    # clock/entropy reads are instants in the current task: one made while a call is in flight (a cookie expiry
    # check, timing a stream's tokens) is sequential, not concurrency. Only calls with a duration can overlap.
    calls = [e for e in recorder.journal.events() if e.kind not in ("TIME", "RAND")]
    for event in sorted(calls, key=lambda e: e.arrival_index):
        if event.arrival_index < latest:
            raise ConcurrentJournalRefused(
                f"{recorder.path} contains calls that overlapped in time ({event.call_id} started while an earlier "
                "call was still in flight). Replaying concurrent runs needs the concurrency scheduler, planned for "
                "M3; this release replays sequential runs only."
            )
        latest = max(latest, event.completion_index)


def install_clock(recorder: Recorder | None) -> None:
    """Patch the clock for whichever recorder is active. Refuses a replay journal with overlapping calls."""
    if recorder is not None and recorder.mode == "replay":
        _check_sequential(recorder)  # before patching anything
    if _installed:
        return

    def patch(owner: Any, name: str, value: Any) -> None:
        _installed.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    # the event loop reads time.monotonic too; a served value would freeze it
    patch(asyncio.base_events.BaseEventLoop, "time", lambda self: _real_monotonic())
    patch(time, "time", _time)
    patch(time, "monotonic", _monotonic)
    patch(time, "sleep", _sleep)
    patch(asyncio, "sleep", _asyncio_sleep)
    patch(asyncio.tasks, "sleep", _asyncio_sleep)
    patch(datetime, "datetime", _Datetime)
    # early bindings (`from time import time`) escape the module patches: rebind them, freezegun-style
    for module_name, module in list(sys.modules.items()):
        if module is None or module_name in ("time", "datetime") or module_name.startswith(_SKIP_PREFIXES):
            continue
        if _is_stdlib(module):
            continue  # e.g. threading's early-bound monotonic drives its own timeouts
        for attribute, value in list(vars(module).items()):
            replacement = _REPLACEMENTS.get(value) if _hashable(value) else None
            if replacement is not None:
                patch(module, attribute, replacement)


def uninstall_clock() -> None:
    while _installed:
        owner, name, original = _installed.pop()
        setattr(owner, name, original)


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


_STDLIB = None


def _is_stdlib(module: Any) -> bool:
    global _STDLIB
    if _STDLIB is None:
        import sysconfig

        _STDLIB = tuple({sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib")})
    path = getattr(module, "__file__", None)
    if path is None:
        return True  # builtin or frozen
    return path.startswith(_STDLIB) and "site-packages" not in path
