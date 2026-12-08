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
# stdlib, plus the console-script dir: a launcher like .venv/bin/pytest is never the user's agent code
_LIBRARY_DIRS = tuple(
    {os.path.realpath(sysconfig.get_paths()[k]) + os.sep for k in ("stdlib", "platstdlib", "scripts")}
)
_NO_USER_FRAME = ("<library>", "", 0)
_user_packages: frozenset[str] = frozenset()


def set_user_packages(names) -> None:
    """Installed (non-editable) packages whose code is the user's agent, so it keys call identity."""
    global _user_packages
    if isinstance(names, str):
        raise TypeError(f"user_packages takes a list of package names, not the string {names!r}")
    _user_packages = frozenset(names)
    _is_library.cache_clear()


@functools.lru_cache(maxsize=4096)
def _is_library(filename: str) -> bool:
    if filename.startswith("<frozen"):
        return True
    parts = Path(filename).parts
    for packages_dir in ("site-packages", "dist-packages"):
        if packages_dir in parts:
            top = parts[parts.index(packages_dir) + 1 :][:1]
            return not top or top[0].removesuffix(".py") not in _user_packages
    real = os.path.realpath(filename)
    return real.startswith(_SELF) or real.startswith(_LIBRARY_DIRS)


def _user_frame() -> FrameType | None:
    """The first frame outside site-packages, the stdlib, launchers and agentreplay, if any."""
    frame = sys._getframe(1)
    while frame is not None:
        if not _is_library(frame.f_code.co_filename):
            return frame
        frame = frame.f_back
    return None


def _module_name(frame: FrameType) -> str:
    name = frame.f_globals.get("__name__", "?")
    if name != "__main__":
        return name
    # `python -m pkg.agent` has a spec; `python agent.py` does not, and `import agent` names it by file
    spec = frame.f_globals.get("__spec__")
    if spec is not None:
        return spec.name
    return Path(frame.f_code.co_filename).stem


def call_id(counts: dict) -> str:
    """Identity that is the same on every machine: module, function, and line offset within the
    function, so a checkout path or an edit elsewhere in the file does not change it."""
    frame = _user_frame()
    if frame is None:
        site = _NO_USER_FRAME  # fully library-driven agent: identity degrades to the occurrence counter
    else:
        code = frame.f_code
        offset = (frame.f_lineno or code.co_firstlineno) - code.co_firstlineno
        site = (_module_name(frame), code.co_qualname, offset)
    occurrence = counts.get(site, 0)
    counts[site] = occurrence + 1
    return f"{site[0]}:{site[1]}+{site[2]}#{occurrence}"


def call_site() -> str:
    """The same frame as file:line, for error messages."""
    frame = _user_frame()
    if frame is None:
        return "<no user frame: called from library code only>"
    return f"{frame.f_code.co_filename}:{frame.f_lineno}"


def request_hash(method: str, url: str, body: bytes) -> str:
    # NUL cannot occur in a method or URL, so no bytes can move between fields without changing the hash
    return hashlib.sha256(method.encode() + b"\0" + url.encode() + b"\0" + body).hexdigest()
