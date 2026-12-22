"""Why not vcrpy: the same refund agent and the same changes, under vcrpy and under agentreplay."""

import asyncio
import sys
import time
from pathlib import Path

import pytest
import vcr
from vcr.errors import CannotOverwriteExistingCassetteException

from agentreplay import ReplayMiss, replay

EXAMPLE = Path(__file__).parents[1] / "examples" / "refund_agent"
JOURNAL = EXAMPLE / "runs" / "refund-8812.journal"  # recorded days before this test runs
BODY = ["method", "scheme", "host", "port", "path", "query", "body"]


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    for name in ("agent", "fake_openai"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import agent
    import fake_openai

    yield agent, fake_openai
    for name in ("agent", "fake_openai"):
        sys.modules.pop(name, None)


def run(demo, request):
    agent, fake_openai = demo
    return asyncio.run(agent.run_agent(request, client=fake_openai.demo_client()))


@pytest.fixture
def cassette(demo, tmp_path):
    path = str(tmp_path / "refund.yaml")
    with vcr.use_cassette(path, record_mode="once"):
        run(demo, "refund order 8812")
    demo[0].REFUNDS.clear()
    return path


def test_changed_prompt_passes_silently_under_vcrpy_default_matching(demo, cassette):
    with vcr.use_cassette(cassette, record_mode="none"):
        result = run(demo, "refund order 8813")
    assert result.answer == "Refunded 42.0 for order 8812: r_99."  # the wrong order, and no error


def test_changed_prompt_raises_divergence_under_agentreplay(demo):
    with pytest.raises(ReplayMiss, match=r"request_changed(.|\n)*body\.messages\[1\]\.content.*8812' → '.*8813"):
        with replay(JOURNAL):
            run(demo, "refund order 8813")


def next_second():
    start = int(time.time())
    while int(time.time()) == start:
        time.sleep(0.01)


def test_timestamped_prompt_breaks_vcrpy_body_matching_but_not_agentreplay(demo, cassette):
    next_second()  # the prompt carries the time to the second
    with pytest.raises(CannotOverwriteExistingCassetteException):
        with vcr.use_cassette(cassette, record_mode="none", match_on=BODY):
            run(demo, "refund order 8812")
    with replay(JOURNAL):
        assert run(demo, "refund order 8812").refund_id == "r_99"


def test_tool_side_effect_reruns_under_vcrpy_but_not_agentreplay(demo, cassette):
    refunds = demo[0].REFUNDS
    with vcr.use_cassette(cassette, record_mode="none"):
        run(demo, "refund order 8812")
    vcr_side_effects = len(refunds)
    refunds.clear()
    with replay(JOURNAL):
        run(demo, "refund order 8812")
    assert (vcr_side_effects, len(refunds)) == (1, 0)
