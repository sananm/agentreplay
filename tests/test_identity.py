import asyncio
import importlib.machinery
import os
import sys
import sysconfig
import threading
from pathlib import Path

import pytest

from agentreplay.identity import call_id, call_site, request_hash


def _three_ids_from_one_site(counts):
    return [call_id(counts) for _ in range(3)]


def _id_from_another_line(counts):
    return call_id(counts)


async def _async_id(counts):
    return call_id(counts)


_FAKELIB = """\
from agentreplay.identity import call_id, call_site


def invoke(fn):
    return _dispatch(fn)


def _dispatch(fn):  # two library frames, so a fixed one-frame skip cannot pass
    return fn()


def call_id_from_library(counts):
    return _inner_call_id(counts)


def _inner_call_id(counts):
    return call_id(counts)


def store_call_id(out):
    out.append(call_id_from_library({}))
"""


@pytest.fixture
def fakelib(tmp_path, monkeypatch):
    lib = tmp_path / "site-packages"
    lib.mkdir()
    (lib / "fakelib.py").write_text(_FAKELIB)
    monkeypatch.syspath_prepend(str(lib))
    monkeypatch.delitem(sys.modules, "fakelib", raising=False)
    import fakelib

    return fakelib


def _site(identity: str) -> str:
    return identity.rsplit("#", 1)[0]


def _id_from_library_only_stack(fakelib) -> str:
    # a thread whose stack is only stdlib + library frames: the prebuilt-agent case
    result = []
    worker = threading.Thread(target=fakelib.store_call_id, args=(result,))
    worker.start()
    worker.join()
    return result[0]


_STEP = "from agentreplay.identity import call_id\ndef agent_step(counts):\n    return call_id(counts)\n"


def _define_in_module(source: str, module: str, filename: str, spec_name: str | None = None):
    namespace = {"__name__": module, "__file__": filename, "__spec__": None}
    if spec_name is not None:
        namespace["__spec__"] = importlib.machinery.ModuleSpec(spec_name, None)
    exec(compile(source, filename, "exec"), namespace)
    return namespace["agent_step"]


def test_same_site_in_a_loop_yields_distinct_ids():
    counts = {}
    ids = [call_id(counts) for _ in range(3)]
    assert len(set(ids)) == 3


def test_same_site_is_stable_across_runs():
    assert _three_ids_from_one_site({}) == _three_ids_from_one_site({})


def test_different_sites_yield_different_ids():
    # separate counters and no #n suffix: the site itself must differ, not just the occurrence
    assert _site(call_id({})) != _site(_id_from_another_line({}))


def test_id_names_the_calling_user_function():
    assert ":test_id_names_the_calling_user_function+" in call_id({})


def test_identity_skips_library_frames(fakelib):
    assert "test_identity.py" in fakelib.invoke(call_site)
    assert ":test_identity_skips_library_frames.<locals>.<lambda>+" in fakelib.invoke(lambda: call_id({}))


def test_library_only_stack_gets_a_constant_site_independent_of_the_entry_point(fakelib):
    # pytest, python -m pytest and an IDE runner have different outermost frames; the id must not
    assert _site(_id_from_library_only_stack(fakelib)) == "<library>:+0"


def test_console_script_launchers_count_as_library_code():
    # .venv/bin/pytest is neither site-packages nor stdlib, but is never the user's agent code
    launcher = os.path.join(sysconfig.get_paths()["scripts"], "pytest")
    identity = _define_in_module(_STEP, "__main__", launcher)({})
    assert ":agent_step+" not in identity  # the launcher frame is skipped...
    assert ":test_console_script_launchers_count_as_library_code+" in identity  # ...the caller is found


def test_script_run_as_main_is_named_like_its_import():
    # record with `python agent.py`, replay from a test that does `import agent`
    as_script = _define_in_module(_STEP, "__main__", "/repo/agent.py", spec_name=None)
    as_import = _define_in_module(_STEP, "agent", "/repo/agent.py")
    assert as_script({}) == as_import({})


def test_module_run_with_dash_m_is_named_by_its_spec():
    as_module = _define_in_module(_STEP, "__main__", "/repo/pkg/agent.py", spec_name="pkg.agent")
    assert as_module({}).startswith("pkg.agent:agent_step+")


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
