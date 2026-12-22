import sqlite3
from contextlib import closing, contextmanager
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest

import agentreplay.pytest_plugin

pytest_plugins = ["pytester"]

AGENT = """
import os

import httpx
import pytest


def handler(request):
    if os.environ.get("AGENTREPLAY_TEST_OFFLINE"):
        raise AssertionError("live call during replay")
    return httpx.Response(200, json={{"path": request.url.path}})


@pytest.mark.replay({mark})
def test_agent():
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert client.get("https://api.example.com/{path}").json() == {{"path": "/{path}"}}
"""


@pytest.fixture(autouse=True)
def ini(pytester):
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")


def agent(pytester, path="a", mark='"r.journal"'):
    pytester.makepyfile(test_agent=AGENT.format(path=path, mark=mark))


def test_plugin_is_registered_as_a_pytest11_entry_point():
    (plugin,) = [e for e in entry_points(group="pytest11") if e.name == "agentreplay"]
    assert plugin.load() is agentreplay.pytest_plugin


def test_record_flag_writes_the_journal_beside_the_test_file(pytester):
    (pytester.path / "agents").mkdir()
    (pytester.path / "agents" / "test_agent.py").write_text(AGENT.format(path="a", mark='"r.journal"'))
    pytester.runpytest("--record").assert_outcomes(passed=1, warnings=0)  # from the project root, not the test's folder
    journal = pytester.path / "agents" / "r.journal"
    assert journal.exists() and journal.with_name("r.journal.blobs").is_dir()
    pytester.runpytest().assert_outcomes(passed=1)


def test_marked_test_replays_without_network(pytester, monkeypatch):
    agent(pytester)
    pytester.runpytest("--record").assert_outcomes(passed=1)
    monkeypatch.setenv("AGENTREPLAY_TEST_OFFLINE", "1")
    pytester.runpytest("--strict-markers").assert_outcomes(passed=1)


def test_divergence_fails_the_test_with_the_call_site_in_the_message(pytester):
    agent(pytester, path="a")
    pytester.runpytest("--record").assert_outcomes(passed=1)
    agent(pytester, path="b")
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*ReplayMiss: request_changed at *test_agent.py:*"])


def test_missing_journal_fails_asking_for_a_recording(pytester):
    agent(pytester)
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*no journal at*r.journal*--record*"])


def test_record_replaces_the_previous_journal_and_its_blobs(pytester):
    agent(pytester)
    pytester.runpytest("--record").assert_outcomes(passed=1)
    stale = pytester.path / "r.journal.blobs" / "stale"
    stale.write_text("from the previous recording")
    pytester.runpytest("--record").assert_outcomes(passed=1)
    assert not stale.exists() and (pytester.path / "r.journal").exists()


def test_unmarked_tests_are_untouched(pytester):
    pytester.makepyfile(
        """
        import agentreplay.context

        def test_plain():
            assert agentreplay.context.active() is None
        """
    )
    pytester.runpytest("--record").assert_outcomes(passed=1)
    pytester.runpytest().assert_outcomes(passed=1)
    assert not list(pytester.path.glob("*.journal"))


def test_async_marked_test_records_and_replays(pytester, monkeypatch):
    pytester.makepyfile(
        test_async="""
        import os

        import httpx
        import pytest


        def handler(request):
            if os.environ.get("AGENTREPLAY_TEST_OFFLINE"):
                raise AssertionError("live call during replay")
            return httpx.Response(200, json={"ok": True})


        @pytest.mark.replay("async.journal")
        @pytest.mark.asyncio
        async def test_agent():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                assert (await client.get("https://api.example.com/")).json() == {"ok": True}
        """
    )
    pytester.runpytest("--record").assert_outcomes(passed=1)
    monkeypatch.setenv("AGENTREPLAY_TEST_OFFLINE", "1")
    pytester.runpytest().assert_outcomes(passed=1)


def test_mark_options_are_passed_through(pytester, monkeypatch):
    calls = []

    def fake(name):
        def session(path, **options):
            calls.append((name, path.name, options))
            yield SimpleNamespace(journal=SimpleNamespace(events=lambda: [SimpleNamespace(call_id="x")]))

        return contextmanager(session)

    monkeypatch.setattr(agentreplay.pytest_plugin, "record", fake("record"))
    monkeypatch.setattr(agentreplay.pytest_plugin, "replay", fake("replay"))
    (pytester.path / "r.journal").touch()
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.replay("r.journal", allow_hosts=["localhost"], faithful_timing=True, user_packages=["myagent"])
        def test_agent():
            pass
        """
    )
    pytester.runpytest().assert_outcomes(passed=1)
    (pytester.path / "r.journal").unlink()  # an empty file: --record refuses to delete what is not a journal
    pytester.runpytest("--record").assert_outcomes(passed=1)
    assert calls == [
        ("replay", "r.journal", {"allow_hosts": ["localhost"], "faithful_timing": True, "user_packages": ["myagent"]}),
        ("record", "r.journal", {"user_packages": ["myagent"]}),  # replay-only options do not apply
    ]


def test_mark_without_a_path_is_an_error(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.replay
        def test_agent():
            pass
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["the replay mark needs the journal path*"])  # the failure itself, not source


def test_record_never_deletes_a_file_that_is_not_a_journal(pytester):
    (pytester.path / "data.json").write_text('{"precious": 1}')
    agent(pytester, mark='"data.json"')
    result = pytester.runpytest("--record")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*NotAJournal*data.json*"])
    assert (pytester.path / "data.json").read_text() == '{"precious": 1}'


def test_record_never_deletes_a_blobs_folder_without_its_journal(pytester):
    kept = pytester.path / "keep.blobs" / "f"
    kept.parent.mkdir()
    kept.write_text("someone else's")
    agent(pytester, mark='"keep"')
    result = pytester.runpytest("--record")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*keep.blobs exists without its journal*"])
    assert kept.read_text() == "someone else's"


@pytest.mark.parametrize("flag", [["--record"], []], ids=["record", "replay"])
def test_two_tests_cannot_share_a_journal(pytester, flag):
    pytester.makepyfile(
        """
        import pytest

        pytestmark = pytest.mark.replay("agent.journal")

        def test_one():
            pass

        @pytest.mark.parametrize("case", ["a", "b"])
        def test_two(case):
            pass
        """
    )
    if not flag:
        pytester.runpytest("--record", "-k", "test_one")
    result = pytester.runpytest(*flag)
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(["*agent.journal is already used by *test_one; give each test its own journal*"])


def test_a_recording_that_captured_nothing_warns(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.replay("empty.journal")
        def test_agent():
            pass
        """
    )
    result = pytester.runpytest("--record")
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*nothing was recorded for test_agent*"])


@pytest.mark.parametrize(
    ("mark", "message"),
    [('""', "the replay mark needs the journal path*"), ('"."', "the replay mark needs the journal path*"),
     ('"r.journal", allow_host=["x"]', "unknown replay mark option allow_host*"),
     ('"r.journal", "extra"', "the replay mark takes one journal path*")],
    ids=["empty", "folder", "misspelled-option", "extra-path"],
)
def test_bad_mark_arguments_fail_in_both_modes(pytester, mark, message):
    agent(pytester, mark=mark)
    for flag in (["--record"], []):
        result = pytester.runpytest(*flag)
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines([message])


def test_record_replaces_a_journal_from_an_older_version(pytester):
    agent(pytester)
    pytester.runpytest("--record").assert_outcomes(passed=1)
    with closing(sqlite3.connect(pytester.path / "r.journal")) as db:  # sqlite3's own `with` does not close
        db.execute("PRAGMA user_version = 0")
    pytester.runpytest("--record").assert_outcomes(passed=1)
    pytester.runpytest().assert_outcomes(passed=1)
