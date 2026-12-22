import pytest
from agent import run_agent
from fake_openai import demo_client


@pytest.mark.replay("runs/refund-8812.journal")
@pytest.mark.asyncio
async def test_refund_agent():
    result = await run_agent("refund order 8812", client=demo_client())
    assert result.refund_id == "r_99"
    assert result.answer == "Refunded 42.0 for order 8812: r_99."
