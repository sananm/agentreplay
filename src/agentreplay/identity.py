"""Structural call identity and request hashing (spec §6.4)."""

from __future__ import annotations

import functools
import hashlib
import os
import sys
import sysconfig
from pathlib import Path
from types import FrameType

_SELF = os.path.realpath(Path(__file__).parent) + os.sep
_STDLIB = tuple({os.path.realpath(sysconfig.get_paths()[k]) + os.sep for k in ("stdlib", "platstdlib")})


@functools.lru_cache(maxsize=4096)
def _is_library(filename: str) -> bool:
    if filename.startswith("<frozen"):
        return True
    parts = Path(filename).parts
    if "site-packages" in parts or "dist-packages" in parts:
        return True
    real = os.path.realpath(filename)
    return real.startswith(_SELF) or real.startswith(_STDLIB)


def _user_frame() -> FrameType:
    """The first frame outside site-packages, the stdlib and agentreplay; else the outermost frame."""
    frame = sys._getframe(1)
    outermost = frame
    while frame is not None:
        if not _is_library(frame.f_code.co_filename):
            return frame
        outermost = frame
        frame = frame.f_back
    return outermost  # fully library-driven agent: identity degrades to the occurrence counter


def call_id(counts: dict) -> str:
    """Identity that is the same on every machine: module, function, and line offset within the
    function, so a checkout path or an edit elsewhere in the file does not change it."""
    frame = _user_frame()
    code = frame.f_code
    offset = (frame.f_lineno or code.co_firstlineno) - code.co_firstlineno
    site = (frame.f_globals.get("__name__", "?"), code.co_qualname, offset)
    occurrence = counts.get(site, 0)
    counts[site] = occurrence + 1
    return f"{site[0]}:{site[1]}+{site[2]}#{occurrence}"


def call_site() -> str:
    """The same frame as file:line, for error messages."""
    frame = _user_frame()
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def request_hash(method: str, url: str, body: bytes) -> str:
    # NUL cannot occur in a method or URL, so no bytes can move between fields without changing the hash
    return hashlib.sha256(method.encode() + b"\0" + url.encode() + b"\0" + body).hexdigest()
