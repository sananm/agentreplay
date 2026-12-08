"""Randomness capture (spec §6.1b, §6.5): replay draws the same random numbers, uuids and tokens.

Patching random.Random.random or uuid.uuid4 would miss early bindings (`from random import random` is a method
of a hidden instance; `from uuid import uuid4` escapes a module patch), so capture happens where they cannot:
the global RNG is seeded from the journal, and OS entropy (os.urandom, random._urandom: uuid4, secrets,
SystemRandom) is recorded and served read by read. What cannot be captured is recorded as a Hole, and replaying
a recording with holes warns, naming them.

Not captured, and not detectable:
- RNGs outside Python's random/os: uuid_utils (the Rust uuid7 behind langchain_core run ids and LangSmith run
  ids), NumPy's default_rng(), and other C extensions.
- random.Random() instances created before install (e.g. tempfile's cached name generator).
- os.urandom bound early (`from os import urandom`) outside the random module.
"""

from __future__ import annotations

import json
import os
import random
import uuid
import warnings
from dataclasses import dataclass
from typing import Any

from agentreplay.clock import journal_value, recorded_read
from agentreplay.context import Recorder, active, is_beneath
from agentreplay.identity import call_site

_real_urandom = os.urandom
_real_random_urandom = random._urandom
_real_seed = random.Random.seed


class IncompleteRecording(UserWarning):
    pass


@dataclass(frozen=True)
class Hole:
    source: str
    call_site: str


def _urandom(size: int) -> bytes:
    return recorded_read(f"os.urandom({size})", lambda: _real_urandom(size), "RAND", bytes.hex, bytes.fromhex)


def _random_urandom(size: int) -> bytes:
    return recorded_read(
        f"random._urandom({size})", lambda: _real_random_urandom(size), "RAND", bytes.hex, bytes.fromhex
    )


def _seed(self: random.Random, a: Any = None, version: int = 2) -> None:
    if a is None:  # seeded from C-level OS entropy, which nothing can capture
        _hole("random.Random(seed=None)")
    return _real_seed(self, a, version)


def _hole(source: str) -> None:
    recorder = active()
    if recorder is None or is_beneath():
        return
    hole = Hole(source, call_site())
    recorder.holes.append(hole)
    if recorder.mode == "record":
        journal_value(recorder, "RAND", {"fn": "hole", "source": source, "call_site": hole.call_site}, "hole")
    else:
        warnings.warn(_incomplete([hole]), IncompleteRecording, stacklevel=3)


def _incomplete(holes: list[Hole]) -> str:
    sources = ", ".join(sorted({f"{h.source} at {h.call_site}" for h in holes}))
    return f"this recording is incomplete, so replay may diverge silently: not captured: {sources}"


_installed: list[tuple[Any, str, Any]] = []
_saved_state: list[Any] = []  # the user's global RNG state, restored on uninstall


def install_entropy(recorder: Recorder | None) -> None:
    """Capture randomness for whichever recorder is active, and seed the global RNG for this one."""
    if not _installed:
        patches = [
            (os, "urandom", _urandom),
            (random, "_urandom", _random_urandom),
            (random.Random, "seed", _seed),
            # the module-level random.seed is the global instance's method, bound before the class patch
            (random, "seed", lambda a=None, version=2: _seed(random._inst, a, version)),
            # uuid1 from C libuuid escapes capture; the Python fallback uses time_ns (clock) and getrandbits (seeded)
            (uuid, "_generate_time_safe", None),
            # uuid1 bumps any timestamp not newer than the last one it issued in this process
            (uuid, "_last_timestamp", uuid._last_timestamp),
        ]
        for owner, name, value in patches:
            _installed.append((owner, name, getattr(owner, name)))
            setattr(owner, name, value)
    if recorder is None:
        return
    if not _saved_state:
        _saved_state.append(random.getstate())
    if recorder.mode == "record":
        seed = int.from_bytes(_real_urandom(16), "big")
        journal_value(recorder, "RAND", {"fn": "random.seed", "value": seed, "reader": "install"}, "install")
        random.seed(seed)
        recorder.rng_seeded = True
        return
    holes = []
    for event in recorder.journal.events():
        if event.kind != "RAND":
            continue
        payload = json.loads(event.value)
        if payload["fn"] == "random.seed":
            random.seed(payload["value"])
            recorder.consumed.add(event.seq)
            recorder.rng_seeded = True
        elif payload["fn"] == "hole":
            holes.append(Hole(payload["source"], payload["call_site"]))
            recorder.consumed.add(event.seq)
    if holes:
        recorder.holes.extend(holes)
        warnings.warn(_incomplete(holes), IncompleteRecording, stacklevel=2)


def uninstall_entropy() -> None:
    while _installed:
        owner, name, original = _installed.pop()
        setattr(owner, name, original)
    if _saved_state:
        random.setstate(_saved_state.pop())
