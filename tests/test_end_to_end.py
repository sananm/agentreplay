"""The refund demo, end to end: its committed journal replays offline, fast, with the recorded result."""

import asyncio
import shutil
import sys
from pathlib import Path

import httpx
import openai
import pytest

from agentreplay import clock, replay

pytest_plugins = ["pytester"]

EXAMPLE = Path(__file__).parents[1] / "examples" / "refund_agent"
JOURNAL = EXAMPLE / "runs" / "refund-8812.journal"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    for name in ("agent", "fake_openai", "test_refund_agent"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import agent

    yield agent
    for name in ("agent", "fake_openai", "test_refund_agent"):
        sys.modules.pop(name, None)


def offline_client():
    def no_network(request):
        raise AssertionError(f"live call during replay: {request.url}")

    return openai.AsyncOpenAI(api_key="sk-none", http_client=httpx.AsyncClient(transport=httpx.MockTransport(no_network)))


def replayed(demo):
    with replay(JOURNAL) as rec:
        result = asyncio.run(demo.run_agent("refund order 8812", client=offline_client()))
    return result, rec.report()


def test_recorded_refund_run_replays_with_zero_egress_and_identical_result(demo):
    result, report = replayed(demo)
    assert (result.refund_id, result.answer) == ("r_99", "Refunded 42.0 for order 8812: r_99.")
    assert demo.REFUNDS == []  # the payments tool was served, not run
    assert (report.divergences, report.unconsumed, report.allowed_egress) == ([], [], [])


def test_replay_does_not_sleep_the_recorded_retry_backoff(demo, monkeypatch):
    slept = []
    real = clock._real_asyncio_sleep

    async def spy(delay, result=None):
        slept.append(delay)
        return await real(delay, result)

    monkeypatch.setattr(clock, "_real_asyncio_sleep", spy)  # reached only through the replay clock's sleep
    replayed(demo)
    assert slept == [0]  # the SDK's backoff after the recorded 503, not slept


@pytest.fixture
def example(pytester, monkeypatch):
    for name in ("agent", "fake_openai", "test_refund_agent"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    shutil.copytree(EXAMPLE, pytester.path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    return pytester


def test_the_example_test_passes_from_its_journal(example):
    example.runpytest("test_refund_agent.py").assert_outcomes(passed=1)


def test_changing_the_prompt_produces_a_divergence_naming_the_step(example):
    agent = example.path / "agent.py"
    agent.write_text(agent.read_text().replace("You handle refunds.", "You handle refunds politely."))
    result = example.runpytest("test_refund_agent.py")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*ReplayMiss: request_changed at *agent.py:*", "*body.messages[[]0].content: differs*"])
