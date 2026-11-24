import asyncio
import sys
from pathlib import Path

import pytest

from agentreplay.identity import call_id, call_site, request_hash


def _three_ids_from_one_site(counts):
    return [call_id(counts) for _ in range(3)]


def _id_from_another_line(counts):
    return call_id(counts)


async def _async_id(counts):
    return call_id(counts)


def call_site_through_fake_library(tmp_path, monkeypatch):
    lib = tmp_path / "site-packages"
    lib.mkdir()
    (lib / "fakelib.py").write_text("def invoke(fn):\n    return fn()\n")
    monkeypatch.syspath_prepend(str(lib))
    import fakelib

    return fakelib.invoke(call_site)


def _define_in_module(source: str, module: str, filename: str):
    namespace = {"__name__": module}
    exec(compile(source, filename, "exec"), namespace)
    return namespace["agent_step"]


def test_same_site_in_a_loop_yields_distinct_ids():
    counts = {}
    ids = [call_id(counts) for _ in range(3)]
    assert len(set(ids)) == 3


def test_same_site_is_stable_across_runs():
    assert _three_ids_from_one_site({}) == _three_ids_from_one_site({})


def test_different_sites_yield_different_ids():
    counts = {}
    assert call_id(counts) != _id_from_another_line(counts)


def test_identity_skips_library_frames(tmp_path, monkeypatch):
    assert "test_identity.py" in call_site_through_fake_library(tmp_path, monkeypatch)
    sys.modules.pop("fakelib", None)


@pytest.mark.asyncio
async def test_same_site_in_fresh_tasks_yields_distinct_ids():
    counts = {}
    ids = [await asyncio.create_task(_async_id(counts)) for _ in range(2)]  # LangGraph shape
    assert ids[0] != ids[1]


def test_request_hash_depends_on_body():
    assert request_hash("POST", "u", b'{"a":1}') != request_hash("POST", "u", b'{"a":2}')


def test_request_hash_cannot_be_forged_by_moving_bytes_between_url_and_body():
    assert request_hash("POST", "u|a", b"b") != request_hash("POST", "u", b"a|b")


def test_call_id_contains_no_machine_specific_path():
    # a journal recorded on a laptop must match when replayed in CI from a different checkout path
    assert str(Path(__file__).parent) not in call_id({})


def test_call_id_survives_unrelated_edits_above_the_call():
    src = "from agentreplay.identity import call_id\ndef agent_step(counts):\n    return call_id(counts)\n"
    before = _define_in_module(src, "agent", "/laptop/repo/agent.py")
    after = _define_in_module("\n\n\n" + src, "agent", "/ci/checkout/agent.py")  # lines shifted, other path
    assert before({}) == after({})
