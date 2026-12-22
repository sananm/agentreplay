"""pytest plugin: `@pytest.mark.replay("journal")` replays a test from its journal; `pytest --record` records it.

The journal path is relative to the test file. Only the test call runs inside the session, not its fixtures.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import pytest

from agentreplay import record, replay
from agentreplay.journal import Journal, UnsupportedJournalVersion

_OPTIONS = ("allow_hosts", "faithful_timing", "user_packages")
_journals = pytest.StashKey[dict]()  # resolved journal path -> nodeid of the test that uses it


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--record", action="store_true", help="agentreplay: record tests marked replay, replacing their journals"
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "replay(path, allow_hosts=(), faithful_timing=False, user_packages=()): replay this test from the journal "
        "at path (relative to the test file); pytest --record records it",
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    mark = item.get_closest_marker("replay")
    if mark is None:
        return (yield)
    path, options = _journal(item, mark)
    recording = item.config.getoption("--record")
    if recording:
        _remove_recording(path)
        session = record(path, user_packages=options.get("user_packages", ()))
    elif not path.exists():
        pytest.fail(f"no journal at {path}; run pytest --record to record it", pytrace=False)
    else:
        session = replay(path, **options)
    with session as recorder:
        result = yield
        if recording and all(e.call_id == "install" for e in recorder.journal.events()):  # only the RNG seed
            warnings.warn(
                pytest.PytestWarning(
                    f"nothing was recorded for {item.name}: no HTTP call, clock read or random draw reached the "
                    "recorder (a test runner task started before the test, like anyio's, does not see it)"
                ),
                stacklevel=1,
            )
        return result


def _journal(item: pytest.Item, mark: pytest.Mark) -> tuple[Path, dict]:
    if len(mark.args) > 1:
        pytest.fail(f"the replay mark takes one journal path, got {mark.args!r}", pytrace=False)
    if not mark.args or not str(mark.args[0]).strip() or (item.path.parent / mark.args[0]).is_dir():
        pytest.fail("the replay mark needs the journal path: @pytest.mark.replay('agent.journal')", pytrace=False)
    for name in mark.kwargs:
        if name not in _OPTIONS:
            pytest.fail(f"unknown replay mark option {name}; it takes {', '.join(_OPTIONS)}", pytrace=False)
    path = (item.path.parent / mark.args[0]).resolve()
    # parametrized tests and module or class marks resolve to one path: --record would keep only the last test
    owner = item.config.stash.setdefault(_journals, {}).setdefault(path, item.nodeid)
    if owner != item.nodeid:
        pytest.fail(f"{path} is already used by {owner}; give each test its own journal", pytrace=False)
    return path, dict(mark.kwargs)


def _remove_recording(path: Path) -> None:
    """--record replaces the journal and every blob of the old recording, and never deletes anything else."""
    blobs = path.with_name(path.name + ".blobs")
    if not path.exists():
        if blobs.exists():
            pytest.fail(f"{blobs} exists without its journal; refusing to delete it", pytrace=False)
        return
    try:
        Journal.open(path).close()  # NotAJournal propagates: someone else's file
    except UnsupportedJournalVersion:
        pass  # an older journal is still ours to replace
    path.unlink()
    shutil.rmtree(blobs, ignore_errors=True)
