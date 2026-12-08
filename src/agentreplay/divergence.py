"""What went wrong on replay, and where (spec §6.6). Reports go to their own file, never the journal."""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentreplay.events import Event

_MAX_DIFF_LINES = 20


@dataclass(frozen=True)
class Divergence:
    kind: Literal["unmatched_request", "request_changed", "rng_drift"]
    call_site: str  # file:line of the user code that made the call
    recorded: str | None  # call_id of the recorded call it was matched to, if any
    observed: str  # call_id of the call made on replay
    detail: str


class ReplayMiss(Exception):
    def __init__(self, divergence: Divergence) -> None:
        super().__init__(f"{divergence.kind} at {divergence.call_site}:\n{divergence.detail}")
        self.divergence = divergence


def find_replay_miss(exc: BaseException) -> ReplayMiss | None:
    """The ReplayMiss inside an exception an SDK wrapped it in (e.g. anthropic's APIConnectionError)."""
    return find_cause(exc, ReplayMiss)


def find_cause(exc: BaseException | None, types: type | tuple[type, ...]) -> BaseException | None:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, types):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@dataclass
class ReplayReport:
    journal_path: Path | None
    divergences: list[Divergence]
    unconsumed: list[Event]
    allowed_egress: list[str] = dataclasses.field(default_factory=list)  # allow_hosts contacted (host:port)

    def write(self, path: Path) -> None:
        path = Path(path)
        if self.journal_path is not None and _same_file(path, Path(self.journal_path)):
            raise ValueError(f"refusing to write the replay report over the journal {path}; replay never modifies it")
        report = {
            "journal": str(self.journal_path),
            "divergences": [dataclasses.asdict(d) for d in self.divergences],
            "unconsumed": [dataclasses.asdict(e) for e in self.unconsumed],
            "allowed_egress": self.allowed_egress,
        }
        path.write_text(json.dumps(report, indent=2))


def diff_requests(recorded: tuple[dict, bytes], observed: tuple[dict, bytes]) -> str:
    """Field-level differences between a recorded request and the one made on replay."""
    (rec_meta, rec_body), (obs_meta, obs_body) = recorded, observed
    lines = [f"{f}: {rec_meta[f]!r} → {obs_meta[f]!r}" for f in ("method", "url") if rec_meta[f] != obs_meta[f]]
    try:
        old, new = json.loads(rec_body), json.loads(obs_body)
    except ValueError:
        if rec_body != obs_body:
            lines.append(f"body: {len(rec_body)} bytes → {len(obs_body)} bytes (not JSON)")
    else:
        _diff_json(old, new, "body", lines)
    if len(lines) > _MAX_DIFF_LINES:
        lines = lines[:_MAX_DIFF_LINES] + [f"… {len(lines) - _MAX_DIFF_LINES} more differences"]
    return "\n".join(lines) or "requests differ only in bytes that do not change their parsed form"


def _diff_json(old: Any, new: Any, path: str, out: list[str]) -> None:
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys(), key=str):
            child = f"{path}.{key}"
            if key not in new:
                out.append(f"{child}: removed (was {_short(old[key])})")
            elif key not in old:
                out.append(f"{child}: added {_short(new[key])}")
            else:
                _diff_json(old[key], new[key], child, out)
    elif isinstance(old, list) and isinstance(new, list):
        for i in range(max(len(old), len(new))):
            child = f"{path}[{i}]"
            if i >= len(new):
                out.append(f"{child}: removed (was {_short(old[i])})")
            elif i >= len(old):
                out.append(f"{child}: added {_short(new[i])}")
            else:
                _diff_json(old[i], new[i], child, out)
    elif isinstance(old, str) and isinstance(new, str) and old != new:
        # long prompts usually change near the end: show where, not just the shared opening
        at = len(os.path.commonprefix([old, new]))
        out.append(f"{path}: differs at char {at}: {_window(old, at)} → {_window(new, at)}")
    elif old != new:
        out.append(f"{path}: {_short(old)} → {_short(new)}")


def _window(text: str, at: int) -> str:
    start, end = max(0, at - 60), at + 80
    return ("…" if start else "") + repr(text[start:end]) + ("…" if end < len(text) else "")


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _same_file(a: Path, b: Path) -> bool:
    # samefile also catches hard links and case variants on case-insensitive filesystems
    if a.exists() and b.exists():
        return os.path.samefile(a, b)
    return a.resolve() == b.resolve()
