"""The journal's event model: one event per boundary crossing (spec §6.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["LLM", "TOOL", "TIME", "RAND"]
Outcome = Literal["ok", "exception"]
Provenance = Literal["transport", "wrap", "adapter"]


@dataclass(frozen=True)
class ErrorInfo:
    type: str
    message: str
    status: int | None
    headers: dict[str, str]


@dataclass(frozen=True)
class Chunk:
    delta_us: int  # gap since the previous chunk (the first: since the response headers)
    size: int  # bytes; the body itself is stored once, in the response blob


@dataclass(frozen=True)
class Event:
    seq: int  # monotonic write order
    arrival_index: int  # when the call was made, on the recorder's shared start/end counter
    completion_index: int  # when the call resolved, on the same counter
    call_id: str  # structural identity (spec §6.4)
    kind: Kind
    outcome: Outcome
    request_hash: str
    request_blob: str | None  # None for clock/entropy reads, which carry their value inline
    response_blob: str | None  # None on exception
    error: ErrorInfo | None  # None on ok
    chunks: tuple[Chunk, ...] | None  # None if not streamed
    terminated_early: bool  # stream abandoned before completion
    started_at: float  # virtual clock
    ended_at: float  # virtual clock
    task_id: str | None
    parent_task_id: str | None
    provenance: Provenance
    value: str | None = None  # JSON value of a TIME/RAND read, stored inline so reads create no blob files
    rng_state: str | None = None  # fingerprint of the seeded global RNG when a call started (drift check)
