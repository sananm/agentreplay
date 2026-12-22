"""pytest plugin: `@pytest.mark.replay("journal")` replays a test from its journal; `pytest --record` records it.

The journal path is relative to the test file. Only the test call runs inside the session, not its fixtures.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentreplay import record, replay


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
    if not mark.args:
        pytest.fail("the replay mark needs the journal path: @pytest.mark.replay('agent.journal')", pytrace=False)
    path = item.path.parent / mark.args[0]
    options = dict(mark.kwargs)
    if item.config.getoption("--record"):
        path.unlink(missing_ok=True)  # --record replaces the journal and every blob of the old recording
        shutil.rmtree(path.with_name(path.name + ".blobs"), ignore_errors=True)
        session = record(path, user_packages=options.get("user_packages", ()))
    elif not path.exists():
        pytest.fail(f"no journal at {path}; run pytest --record to record it", pytrace=False)
    else:
        session = replay(path, **options)
    with session:
        return (yield)
