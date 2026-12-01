"""The ambient recorder: patched code finds the active journal through a ContextVar (spec §6.1a)."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from agentreplay.blobs import BlobStore
from agentreplay.divergence import Divergence, ReplayReport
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

    def report(self) -> ReplayReport:
        unconsumed = [e for e in self.journal.events() if e.seq not in self.consumed]
        return ReplayReport(self.path, list(self.divergences), unconsumed)

    def close(self) -> None:
        self.journal.close()


def _blob_dir(journal_path: Path) -> Path:
    # blobs sit beside the journal, so the pair can be committed and shared together
    return journal_path.with_name(journal_path.name + ".blobs")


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
    token = _beneath.set(True)
    try:
        yield
    finally:
        _beneath.reset(token)
