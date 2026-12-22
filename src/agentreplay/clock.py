"""The virtual clock for single-task journals (spec §6.5).

Recording journals every clock read the agent makes as a TIME event, value inline. Replay serves those values
back in order, checking each read comes from the same code; sleeps return at once. Reads made beneath a
boundary (inside the HTTP stack or a tool body) always use the real clock and are never journaled.
"""

from __future__ import annotations

import asyncio
import asyncio.base_events
import collections
import copyreg
import datetime
import json
import os
import sys
import sysconfig
import threading
import time
from typing import Any

from agentreplay.context import Recorder, active, current_task_name, is_beneath, parent_task_name
from agentreplay.divergence import ReplayMiss
from agentreplay.events import Event
from agentreplay.identity import call_id, request_hash

_real_time = time.time
_real_monotonic = time.monotonic
_real_time_ns = time.time_ns
_real_monotonic_ns = time.monotonic_ns
_real_perf_counter = time.perf_counter
_real_perf_counter_ns = time.perf_counter_ns
_real_localtime = time.localtime
_real_gmtime = time.gmtime
_real_strftime = time.strftime
_real_ctime = time.ctime
_real_asctime = time.asctime
_real_sleep = time.sleep
_real_asyncio_sleep = asyncio.sleep
_real_datetime = datetime.datetime

# Modules whose timing belongs to the runtime, not the agent: their early bindings stay real.
_SKIP_PREFIXES = ("asyncio", "anyio", "httpcore", "httpx", "agentreplay", "_pytest", "pytest")
# ...except their sleeps: anyio's backend binds asyncio.sleep early, and the SDKs' retry backoff sleeps through it
# (beneath a boundary, as in the HTTP stack itself, sleeps are real anyway)
_SLEEPS_REBOUND_IN = ("anyio", "httpcore", "httpx")
# Observability reads never change what an agent does; journaling them would make replay depend on the log
# level or on whether tracing is on, so they always get the real clock.
_UNRECORDED_READERS = ("logging", "langsmith", "opentelemetry")


class ConcurrentJournalRefused(Exception):
    pass


# For entropy the first caller is always the stdlib wrapper (uuid.uuid4, SystemRandom); name who called that.
_READER_SKIP = {"TIME": ("agentreplay",), "RAND": ("agentreplay", "uuid", "random", "secrets")}


def _in(module: str, packages: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in packages)


def _reader(skip: tuple[str, ...] = ("agentreplay",)) -> str:
    """module:function of the code that asked for the value (the first frame outside `skip`)."""
    frame = sys._getframe(2)
    while frame is not None and _in(frame.f_globals.get("__name__", ""), skip):
        frame = frame.f_back
    if frame is None:
        return "?"
    return f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_qualname}"


def recorded_read(name: str, real: Any, kind: str = "TIME", encode: Any = None, decode: Any = None) -> Any:
    """Record (or serve, on replay) one nondeterministic read: a clock read here, an entropy read in entropy.py."""
    recorder = active()
    if recorder is None or is_beneath() or _importing():
        return real()
    reader = _reader(_READER_SKIP[kind])
    if reader.startswith(_UNRECORDED_READERS):
        return real()
    if recorder.mode == "record":
        value = real()
        journal_value(recorder, kind, {"fn": name, "value": encode(value) if encode else value, "reader": reader})
        return value
    served = _serve(recorder, kind, name, reader)
    return decode(served) if decode else served


def _importing() -> bool:
    """A read made while a module is being imported happens only in a process that had not imported it yet
    (lazy imports), so recording it would make replay depend on what ran earlier in the process."""
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_filename.startswith("<frozen importlib._bootstrap"):
            return True
        frame = frame.f_back
    return False


def journal_value(recorder: Recorder, kind: str, payload: dict, identity: str | None = None) -> None:
    """identity: pass one for events replay does not serve in order (seed, holes), so they never use up an
    occurrence number at a call site that replay's own reads will count."""
    arrival = recorder.tick()
    identity = call_id(recorder.site_counts) if identity is None else identity
    now = _real_time()
    event = Event(
        seq=recorder.next_seq(), arrival_index=arrival, completion_index=recorder.tick(), call_id=identity,
        kind=kind, outcome="ok", request_hash=request_hash(kind, payload["fn"], b""), request_blob=None,
        response_blob=None, error=None, chunks=None, terminated_early=False, started_at=now, ended_at=now,
        task_id=current_task_name(), parent_task_id=parent_task_name(), provenance="transport",
        value=json.dumps(payload),
    )
    recorder.journal.append(event, durable=False)  # batched: committed with the next call, or on close


# Events of a read kind that are not reads served in order (written once at install by entropy.py).
NOT_SERVED = ("random.seed", "hole")


class _Reads:
    """The recorded reads of one kind in one replay, served strictly in order."""

    def __init__(self, recorder: Recorder, kind: str) -> None:
        self.queue = collections.deque(
            e for e in recorder.journal.events() if e.kind == kind and json.loads(e.value)["fn"] not in NOT_SERVED
        )
        self.lock = threading.Lock()


_reads_lock = threading.Lock()


def _serve(recorder: Recorder, kind: str, name: str, reader: str) -> Any:
    if recorder.halted is not None:
        raise ReplayMiss(recorder.halted)
    what = "the clock" if kind == "TIME" else "entropy"
    identity = call_id(recorder.site_counts)
    with _reads_lock:
        by_kind = getattr(recorder, "_reads", None)
        if by_kind is None:
            by_kind = recorder._reads = {}
        reads = by_kind.get(kind)
        if reads is None:
            reads = by_kind[kind] = _Reads(recorder, kind)
    with reads.lock:
        if not reads.queue:
            recorder.diverge(
                "unmatched_request", None, identity,
                f"{reader} read {what} ({name}) at {identity}, but the recording has no more {kind} reads",
            )
        event = reads.queue[0]
        recorded = json.loads(event.value)
        if event.call_id != identity or recorded["fn"] != name or recorded.get("reader") != reader:
            # serving it anyway would shift every later reading onto the wrong caller
            recorder.diverge(
                "request_changed", event.call_id, identity,
                f"reads of {what} changed order: the recording has {recorded['fn']} read by {recorded.get('reader')} "
                f"at {event.call_id}; this replay reads {name} by {reader} at {identity}",
            )
        reads.queue.popleft()
        recorder.consumed.add(event.seq)
        return recorded["value"]


def _is_replaying() -> bool:
    recorder = active()
    return recorder is not None and recorder.mode == "replay" and not is_beneath()


def _time() -> float:
    return recorded_read("time.time", _real_time)


def _monotonic() -> float:
    return recorded_read("time.monotonic", _real_monotonic)


def _time_ns() -> int:
    return recorded_read("time.time_ns", _real_time_ns)


def _monotonic_ns() -> int:
    return recorded_read("time.monotonic_ns", _real_monotonic_ns)


def _perf_counter() -> float:
    return recorded_read("time.perf_counter", _real_perf_counter)


def _perf_counter_ns() -> int:
    return recorded_read("time.perf_counter_ns", _real_perf_counter_ns)


# The no-argument forms read the current time; route them through the recorded time.time.
def _localtime(secs: float | None = None) -> time.struct_time:
    return _real_localtime(_time() if secs is None else secs)


def _gmtime(secs: float | None = None) -> time.struct_time:
    return _real_gmtime(_time() if secs is None else secs)


def _strftime(fmt: str, t: Any = None) -> str:
    return _real_strftime(fmt, _real_localtime(_time()) if t is None else t)


def _ctime(secs: float | None = None) -> str:
    return _real_ctime(_time() if secs is None else secs)


def _asctime(t: Any = None) -> str:
    return _real_asctime(_real_localtime(_time()) if t is None else t)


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
    """Stands in for datetime.datetime while installed. Only now()/utcnow() differ (they read the patched
    time.time, so they are journaled and served); constructing one always returns a real datetime, so
    serializers, checkpoint codecs and type-keyed lookups never meet this class."""

    def __new__(cls, *args: Any, **kwargs: Any) -> datetime.datetime:
        return _real_datetime(*args, **kwargs)

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return _real_datetime.fromtimestamp(time.time(), tz)

    @classmethod
    def utcnow(cls) -> datetime.datetime:
        return _real_datetime.fromtimestamp(time.time(), datetime.timezone.utc).replace(tzinfo=None)


# pickle finds a class by module + name: under these names it resolves to whatever datetime.datetime is when
# the pickle is loaded, so pickles made while installed load with or without agentreplay.
_Datetime.__module__, _Datetime.__name__, _Datetime.__qualname__ = "datetime", "datetime", "datetime"


def _reduce_datetime(value: datetime.datetime) -> tuple:
    return (_Datetime, value.__reduce__()[1])


_REPLACEMENTS = {
    id(original): (original, replacement)
    for original, replacement in [
        (_real_time, _time), (_real_monotonic, _monotonic), (_real_time_ns, _time_ns),
        (_real_monotonic_ns, _monotonic_ns), (_real_perf_counter, _perf_counter),
        (_real_perf_counter_ns, _perf_counter_ns), (_real_localtime, _localtime), (_real_gmtime, _gmtime),
        (_real_strftime, _strftime), (_real_ctime, _ctime), (_real_asctime, _asctime), (_real_sleep, _sleep),
        (_real_asyncio_sleep, _asyncio_sleep), (_real_datetime, _Datetime),
    ]
}
_TIME_FUNCTIONS = {
    "time": _time, "monotonic": _monotonic, "time_ns": _time_ns, "monotonic_ns": _monotonic_ns,
    "perf_counter": _perf_counter, "perf_counter_ns": _perf_counter_ns, "localtime": _localtime, "gmtime": _gmtime,
    "strftime": _strftime, "ctime": _ctime, "asctime": _asctime, "sleep": _sleep,
}
_SLEEPS = (_real_sleep, _real_asyncio_sleep)
_installed: list[tuple[Any, str, Any]] = []  # (owner, attribute, original) to restore
_NOT_SET = object()


def _check_sequential(recorder: Recorder) -> None:
    refusal = (
        f"{recorder.path} contains work that overlapped in time ({{what}}). Replaying concurrent runs needs the "
        "concurrency scheduler, planned for M3; this release replays sequential runs only."
    )
    events = recorder.journal.events()
    # A clock/entropy read is an instant. One made in the call's own task while it is in flight (a cookie expiry
    # check, timing a stream's tokens) is sequential; one from another task means two tasks really ran at once.
    calls = sorted((e for e in events if e.kind not in ("TIME", "RAND")), key=lambda e: e.arrival_index)
    # Local tool calls (ToolNode runs a message's tool calls in parallel) may overlap each other: their bodies are
    # unjournaled and each is matched by tool name and arguments, so serving them needs no schedule.
    latest = latest_non_tool = -1
    for call in calls:
        tool = call.provenance == "adapter"
        if call.arrival_index < (latest_non_tool if tool else latest):
            raise ConcurrentJournalRefused(refusal.format(what=f"{call.call_id} started while an earlier call was in flight"))
        latest = max(latest, call.completion_index)
        if not tool:
            latest_non_tool = max(latest_non_tool, call.completion_index)
    for read in (e for e in events if e.kind in ("TIME", "RAND")):
        for call in (c for c in calls if c.provenance != "adapter"):  # replay serves reads in order, keyed by site
            if call.arrival_index < read.arrival_index < call.completion_index and call.task_id != read.task_id:
                raise ConcurrentJournalRefused(
                    refusal.format(what=f"task {read.task_id} read {read.kind} while {call.call_id} was in flight in {call.task_id}")
                )


def install_clock(recorder: Recorder | None) -> None:
    """Patch the clock for whichever recorder is active. Refuses a replay journal with overlapping work."""
    if recorder is not None and recorder.mode == "replay":
        _check_sequential(recorder)  # before patching anything
    if _installed:
        return
    try:
        _install()
    except BaseException:
        uninstall_clock()  # never leave the clock half-installed
        raise


def _install() -> None:
    def patch(owner: Any, name: str, value: Any) -> None:
        _installed.append((owner, name, owner.__dict__.get(name, _NOT_SET) if isinstance(owner, type) else getattr(owner, name)))
        setattr(owner, name, value)

    # the event loop reads time.monotonic too; a served value would freeze it
    patch(asyncio.base_events.BaseEventLoop, "time", lambda self: _real_monotonic())
    for name, replacement in _TIME_FUNCTIONS.items():
        patch(time, name, replacement)
    patch(asyncio, "sleep", _asyncio_sleep)
    patch(asyncio.tasks, "sleep", _asyncio_sleep)
    patch(datetime, "datetime", _Datetime)
    copyreg.pickle(_real_datetime, _reduce_datetime)
    _installed.append((copyreg.dispatch_table, _real_datetime, _NOT_SET))
    # early bindings (`from time import time`) escape the module patches: rebind them, freezegun-style
    for module_name, module in list(sys.modules.items()):
        if module is None or module_name in ("time", "datetime") or _is_stdlib(module):
            continue  # e.g. threading/queue's early-bound monotonic drive their own timeouts
        only_sleeps = module_name.startswith(_SKIP_PREFIXES)
        if only_sleeps and not module_name.startswith(_SLEEPS_REBOUND_IN):
            continue
        for attribute, value in list(vars(module).items()):
            entry = _REPLACEMENTS.get(id(value))  # by identity: never hash arbitrary module globals
            if entry is not None and entry[0] is value and (not only_sleeps or value in _SLEEPS):
                patch(module, attribute, entry[1])


def uninstall_clock() -> None:
    while _installed:
        owner, name, original = _installed.pop()
        if owner is copyreg.dispatch_table:
            owner.pop(name, None)
        elif original is _NOT_SET:
            delattr(owner, name)
        else:
            setattr(owner, name, original)


_STDLIB = tuple({os.path.realpath(sysconfig.get_paths()[k]) + os.sep for k in ("stdlib", "platstdlib")})


def _is_stdlib(module: Any) -> bool:
    path = getattr(module, "__file__", None)
    if path is None:
        return True  # builtin or frozen
    real = os.path.realpath(path)  # Homebrew: sysconfig says /opt/homebrew/opt/..., files live in .../Cellar/...
    return real.startswith(_STDLIB) and "site-packages" not in real
