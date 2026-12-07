"""The ambient recorder: patched code finds the active journal through a ContextVar (spec §6.1a)."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import random
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from agentreplay.blobs import BlobStore
from agentreplay.divergence import Divergence, ReplayMiss, ReplayReport
from agentreplay.identity import call_site
from agentreplay.journal import Journal

Mode = Literal["record", "replay"]

_active: ContextVar[Recorder | None] = ContextVar("agentreplay_active", default=None)
_beneath: ContextVar[bool] = ContextVar("agentreplay_beneath", default=False)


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
        unconsumed = [e for e in self.journal.events() if e.seq not in self.consumed]
        return ReplayReport(self.path, list(self.divergences), unconsumed)

    def close(self) -> None:
        self.journal.close()


def _blob_dir(journal_path: Path) -> Path:
    # blobs sit beside the journal, so the pair can be committed and shared together
    return journal_path.with_name(journal_path.name + ".blobs")


def rng_fingerprint() -> str:
    """A short hash of the global RNG state: equal on record and replay only if both drew it equally often."""
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()[:16]


def current_task_name() -> str | None:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # sync code, no running loop
        return None
    return task.get_name() if task is not None else None


def active() -> Recorder | None:
    return _active.get()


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
    state = random.getstate() if outermost else None
    token = _beneath.set(True)
    try:
        yield
    finally:
        _beneath.reset(token)
        if outermost:
            random.setstate(state)
