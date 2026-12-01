"""Chunk capture and replay for streamed bodies: one event per call, carrying its ordered chunks (spec §6.2).

The body is stored once, in the response blob; each Chunk records only its size and the gap before it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator

from agentreplay.events import Chunk

_real_perf_ns = time.perf_counter_ns  # deltas measure real time even after a virtual clock patches time
# faithful timing exists to pace a replay in real time, which the replay clock's instant sleeps would undo
_real_sleep = time.sleep
_real_asyncio_sleep = asyncio.sleep


class ChunkRecorder:
    """Collects a body as it streams past, with how long each chunk took to arrive."""

    def __init__(self) -> None:
        self._parts: list[tuple[int, bytes]] = []
        self._waiting_since = _real_perf_ns()

    def waiting(self) -> None:
        """Call before asking for the next chunk: the gap counts the network wait, not the consumer's own work."""
        self._waiting_since = _real_perf_ns()

    def add(self, data: bytes) -> None:
        if not data:
            return
        self._parts.append(((_real_perf_ns() - self._waiting_since) // 1000, data))

    @property
    def body(self) -> bytes:
        return b"".join(data for _, data in self._parts)

    def chunks(self, cut_short: bool = False) -> tuple[Chunk, ...] | None:
        """The chunk list, or None for a complete body that arrived in one piece (not streamed)."""
        if len(self._parts) < 2 and not cut_short:
            return None
        return tuple(Chunk(delta_us=delta, size=len(data)) for delta, data in self._parts)


def split(body: bytes, chunks: tuple[Chunk, ...]) -> list[bytes]:
    if sum(c.size for c in chunks) != len(body):
        raise ValueError(f"chunk sizes add up to {sum(c.size for c in chunks)} bytes but the body has {len(body)}")
    parts, offset = [], 0
    for chunk in chunks:
        parts.append(body[offset : offset + chunk.size])
        offset += chunk.size
    return parts


def iter_chunks(body: bytes, chunks: tuple[Chunk, ...], faithful_timing: bool = False) -> Iterator[bytes]:
    """The recorded chunks of a body; with faithful_timing, each after its recorded wait."""
    for chunk, part in zip(chunks, split(body, chunks)):
        if faithful_timing:
            _real_sleep(chunk.delta_us / 1e6)
        yield part


async def replay_stream(body: bytes, chunks: tuple[Chunk, ...], faithful_timing: bool = False) -> AsyncIterator[bytes]:
    """The recorded chunks of a body; with faithful_timing, each after its recorded wait."""
    for chunk, part in zip(chunks, split(body, chunks)):
        if faithful_timing:
            await _real_asyncio_sleep(chunk.delta_us / 1e6)
        yield part
