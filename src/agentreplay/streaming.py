"""Chunk capture and replay for streamed bodies: one event per call, carrying its ordered chunks (spec §6.2)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator

from agentreplay.blobs import BlobStore
from agentreplay.events import Chunk

_real_perf_ns = time.perf_counter_ns  # deltas measure real time even after a virtual clock patches time


class ChunkRecorder:
    """Collects a body as it streams past, with the gap before each chunk."""

    def __init__(self) -> None:
        self._parts: list[tuple[int, bytes]] = []
        self._last = _real_perf_ns()  # the first gap is from the response headers to the first byte

    def add(self, data: bytes) -> None:
        if not data:
            return
        now = _real_perf_ns()
        self._parts.append(((now - self._last) // 1000, data))
        self._last = now

    @property
    def body(self) -> bytes:
        return b"".join(data for _, data in self._parts)

    def chunks(self, store: BlobStore, cut_short: bool = False) -> tuple[Chunk, ...] | None:
        """The chunk list, or None for a complete body that arrived in one piece (not streamed)."""
        if len(self._parts) < 2 and not cut_short:
            return None
        return tuple(Chunk(delta_us=delta, blob=store.put(data)) for delta, data in self._parts)


def iter_chunks(chunks: tuple[Chunk, ...], store: BlobStore) -> Iterator[bytes]:
    for chunk in chunks:
        yield store.get(chunk.blob)


async def replay_stream(chunks: tuple[Chunk, ...], store: BlobStore) -> AsyncIterator[bytes]:
    """The recorded chunks, back to back with no waiting."""
    for chunk in chunks:
        yield store.get(chunk.blob)
