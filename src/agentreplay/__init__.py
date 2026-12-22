"""Deterministic record/replay for Python LLM agents."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from agentreplay import transport
from agentreplay.adapters import install_adapters, uninstall_adapters
from agentreplay.clock import ConcurrentJournalRefused, install_clock, uninstall_clock
from agentreplay.context import Recorder, install_task_parents, uninstall_task_parents, use
from agentreplay.divergence import Divergence, ReplayMiss, ReplayReport, find_cause, find_replay_miss
from agentreplay.entropy import IncompleteRecording, install_entropy, uninstall_entropy
from agentreplay.guard import EgressBlocked, allowed_egress, install_guard, uninstall_guard
from agentreplay.identity import set_user_packages
from agentreplay.wrap import (
    RecordedError,
    RetryFidelityUnavailable,
    UnserializableResult,
    UntrustedResultType,
    tool,
    warn_if_retries_opaque,
)

__all__ = [
    "ConcurrentJournalRefused", "Divergence", "EgressBlocked", "IncompleteRecording", "RecordedError", "Recorder",
    "ReplayMiss", "ReplayReport", "RetryFidelityUnavailable", "SessionActive", "UnserializableResult",
    "UntrustedResultType", "find_replay_miss", "record", "replay", "tool",
]


class SessionActive(Exception):
    """The clock and the seeded global RNG are process-wide: only one record()/replay() runs at a time."""


_session: tuple[Path, str] | None = None  # (journal, "recording" | "replaying")
_session_lock = threading.Lock()


@contextmanager
def record(path: str | Path, *, user_packages: Iterable[str] = ()) -> Iterator[Recorder]:
    """Record a run: HTTP calls, clock reads and randomness are journaled to path (and path.blobs)."""
    path = Path(path)
    with _claim(path, "recording"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with _running(Recorder.record_to(path), user_packages) as recorder:
            yield recorder


@contextmanager
def replay(
    path: str | Path, *, allow_hosts: Iterable[str] = (), faithful_timing: bool = False,
    user_packages: Iterable[str] = (),
) -> Iterator[Recorder]:
    """Replay a recorded run from its journal; any connection the journal does not serve raises EgressBlocked
    unless its host is in allow_hosts ("host" or "host:port")."""
    path = Path(path)
    with _claim(path, "replaying"):
        recorder = Recorder.replay_from(path)
        recorder.faithful_timing = faithful_timing
        with _running(recorder, user_packages, list(allow_hosts)) as recorder:
            yield recorder


@contextmanager
def _claim(path: Path, doing: str) -> Iterator[None]:
    global _session
    with _session_lock:
        if _session is not None:
            raise SessionActive(
                f"cannot start a session for {path}: this process is still {_session[1]} {_session[0]} (the clock "
                "and the global random number generator are process-wide)"
            )
        _session = (path, doing)
    try:
        yield
    finally:
        _session = None


@contextmanager
def _running(recorder: Recorder, user_packages: Iterable[str], allow_hosts: list[str] | None = None):
    try:
        set_user_packages(user_packages)
        transport.install()
        install_adapters()
        install_task_parents()
        install_clock(recorder)
        install_entropy(recorder)
        if recorder.mode == "replay":
            install_guard(allow_hosts)
            warn_if_retries_opaque(recorder)
        with use(recorder):
            yield recorder
        if recorder.refused:  # e.g. ToolNode turned it into an error message and the run went on
            raise recorder.refused[0]
    except Exception as exc:
        if recorder.refused and exc is not recorder.refused[0]:
            raise recorder.refused[0] from exc
        # SDKs wrap what a boundary raised (anthropic: every exception); surface the cause itself
        cause = find_cause(exc, (ReplayMiss, EgressBlocked))
        if cause is not None and cause is not exc:
            raise cause from exc
        raise
    finally:
        if recorder.mode == "replay":
            recorder.allowed_egress = allowed_egress()
        uninstall_guard()
        uninstall_entropy()
        uninstall_clock()
        uninstall_task_parents()
        uninstall_adapters()
        transport.uninstall()
        set_user_packages(())
        recorder.close()
