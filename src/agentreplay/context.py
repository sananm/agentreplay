"""The ambient recorder: patched code finds the active journal through a ContextVar (spec §6.1a)."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import itertools
import random
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal, TypeVar

from agentreplay.blobs import BlobStore
from agentreplay.divergence import Divergence, ReplayMiss, ReplayReport
from agentreplay.identity import call_site
from agentreplay.journal import Journal

Mode = Literal["record", "replay"]

_active: ContextVar[Recorder | None] = ContextVar("agentreplay_active", default=None)
_beneath: ContextVar[bool] = ContextVar("agentreplay_beneath", default=False)
_parent_task: ContextVar[str | None] = ContextVar("agentreplay_parent_task", default=None)
T = TypeVar("T")
_rng_lock = threading.Lock()
_rng_depth = 0  # outermost boundaries in flight, across threads and tasks
_rng_saved: Any = None


class Recorder:
    def __init__(self, journal: Journal, blobs: BlobStore, mode: Mode, path: Path | None = None) -> None:
        self.journal = journal
        self.blobs = blobs
        self.mode = mode
        self.path = path
        self.consumed: set[int] = set()  # seqs of recorded events already served on replay
        self.divergences: list[Divergence] = []
        # Strict policy: after the first miss every later call re-raises it, so SDK retries add no divergences.
        self.halted: Divergence | None = None
        self.faithful_timing = False  # replay streamed chunks with their recorded gaps
        self.holes: list = []  # entropy.Hole: nondeterminism this recording could not capture
        self.rng_seeded = False  # the global RNG was seeded from this journal (entropy capture installed)
        self.site_counts: dict = {}  # per-run call_id occurrence counters
        self.refused: list[Exception] = []  # results a boundary could not journal or rebuild
        self.allowed_egress: list[str] = []  # allow_hosts entries contacted, filled in when replay() ends
        self.closed = False
        self._final_report: ReplayReport | None = None
        self._ticks = itertools.count()  # one counter for arrivals and completions, so overlap is decidable
        self._seq = itertools.count()

    def tick(self) -> int:
        return next(self._ticks)

    def next_seq(self) -> int:
        return next(self._seq)

    @classmethod
    def record_to(cls, path: Path) -> Recorder:
        path = Path(path).absolute()  # fixed now, so a later chdir cannot split journal and blobs
        return cls(Journal.create(path), BlobStore(_blob_dir(path)), "record", path)

    @classmethod
    def replay_from(cls, path: Path) -> Recorder:
        path = Path(path).absolute()
        return cls(Journal.open(path), BlobStore(_blob_dir(path)), "replay", path)

    def diverge(self, kind: str, recorded: str | None, observed: str, detail: str) -> None:
        """Record a divergence, halt replay (strict policy) and raise it at the user's call site."""
        divergence = Divergence(kind=kind, call_site=call_site(), recorded=recorded, observed=observed, detail=detail)
        self.divergences.append(divergence)
        self.halted = divergence
        raise ReplayMiss(divergence)

    def report(self) -> ReplayReport:
        if self._final_report is not None:
            return self._final_report
        unconsumed = [e for e in self.journal.events() if e.seq not in self.consumed]
        return ReplayReport(self.path, list(self.divergences), unconsumed, list(self.allowed_egress))

    def close(self) -> None:
        if self.closed:
            return
        if self.mode == "replay":
            self._final_report = self.report()  # the journal closes; the report stays readable
        self.closed = True
        self.journal.close()

    def wrap(self, client: T) -> T:
        """A proxy whose awaited methods are journaled (spec §5.3). Like every boundary it resolves the
        active recorder at call time, so it may outlive this one."""
        from agentreplay.wrap import Proxy

        return Proxy(client, type(client).__name__)


def _blob_dir(journal_path: Path) -> Path:
    # blobs sit beside the journal, so the pair can be committed and shared together
    return journal_path.with_name(journal_path.name + ".blobs")


def rng_fingerprint() -> str:
    """A short hash of the global RNG state: equal on record and replay only if both drew it equally often.
    While boundaries run (in parallel threads or tasks) it is the state they all started from."""
    with _rng_lock:
        state = _rng_saved if _rng_depth else random.getstate()
    return hashlib.sha256(repr(state).encode()).hexdigest()[:16]


def current_task_name() -> str | None:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # sync code, no running loop
        return None
    return task.get_name() if task is not None else None


def parent_task_name() -> str | None:
    """The name of the task that created the current one (set by install_task_parents)."""
    return _parent_task.get() if current_task_name() is not None else None


def install_task_parents() -> None:
    """Every task created on any event loop carries its creator's name in its context. A task factory would
    do this per loop, but record() may be entered before the loop exists (around asyncio.run)."""
    if "create_task" in _task_patch:
        return
    real = asyncio.BaseEventLoop.create_task

    @functools.wraps(real)
    def create_task(self: Any, coro: Any, *args: Any, context: contextvars.Context | None = None, **kwargs: Any):
        # a given context is the one the task runs in (only our private variable changes in it)
        parent = current_task_name()
        if context is None:
            context = contextvars.copy_context()
        try:
            context.run(_parent_task.set, parent)
        except RuntimeError:  # the context is entered right now (the caller's own): the task gets a copy
            context = context.copy()
            context.run(_parent_task.set, parent)
        return real(self, coro, *args, context=context, **kwargs)

    _task_patch["create_task"] = real
    asyncio.BaseEventLoop.create_task = create_task


def uninstall_task_parents() -> None:
    if "create_task" in _task_patch:
        asyncio.BaseEventLoop.create_task = _task_patch.pop("create_task")


_task_patch: dict[str, Any] = {}


def active() -> Recorder | None:
    recorder = _active.get()
    # a task outliving its session still holds the recorder in its context: pass through, never crash
    return None if recorder is None or recorder.closed else recorder


@contextmanager
def use(recorder: Recorder) -> Iterator[Recorder]:
    token = _active.set(recorder)
    try:
        yield recorder
    finally:
        _active.reset(token)


def is_beneath() -> bool:
    return _beneath.get()


@contextmanager
def beneath() -> Iterator[None]:
    """Marks a boundary's inner work: clock and entropy calls made here are not journaled."""
    outermost = not _beneath.get()
    # The global RNG is seeded, not served: a draw in a boundary's inner work (a tool body's jitter) runs only
    # while recording and would shift every later draw, so the boundary leaves the RNG as it found it.
    # Boundaries running at once share one saved state, restored when the last one ends: each restoring its own
    # would leave whatever state the last thread to finish saw.
    global _rng_depth, _rng_saved
    if outermost:
        with _rng_lock:
            if _rng_depth == 0:
                _rng_saved = random.getstate()
            _rng_depth += 1
    token = _beneath.set(True)
    try:
        yield
    finally:
        _beneath.reset(token)
        if outermost:
            with _rng_lock:
                _rng_depth -= 1
                if _rng_depth == 0:
                    random.setstate(_rng_saved)
