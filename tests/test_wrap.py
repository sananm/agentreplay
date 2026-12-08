import enum
import gc
import sys
import types

import httpx2
import openai
import pydantic
import pytest

import agentreplay
from agentreplay import (
    ReplayMiss,
    RetryFidelityUnavailable,
    UnserializableResult,
    UntrustedResultType,
    record,
    replay,
)
from agentreplay.journal import Journal

calls = []


@agentreplay.tool  # module scope: no recorder exists yet
async def lookup(order_id: str) -> dict:
    calls.append(order_id)
    return {"order": order_id, "status": "shipped"}


@agentreplay.tool
def total(prices: list[float]) -> float:
    calls.append(prices)
    return sum(prices)


@agentreplay.tool
def fails(reason: str) -> None:
    calls.append(reason)
    raise ValueError(reason)


@pytest.fixture(autouse=True)
def reset():
    calls.clear()


@pytest.mark.asyncio
async def test_tool_without_a_recorder_just_calls_through():
    assert await lookup("o1") == {"order": "o1", "status": "shipped"} and total([1.0, 2.0]) == 3.0
    assert calls == ["o1", [1.0, 2.0]]


async def tool_agent():
    return await lookup("o1"), total([1.5, 2.5])


@pytest.mark.asyncio
async def test_tools_replay_their_recorded_results_without_running(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        recorded = await tool_agent()
    calls.clear()
    with replay(path) as rec:
        assert await tool_agent() == recorded
    assert calls == [] and rec.report().unconsumed == []
    with Journal.open(path) as journal:
        events = [e for e in journal.events() if e.kind == "TOOL"]
    assert [e.provenance for e in events] == ["wrap", "wrap"]


def test_a_recorded_tool_error_is_reraised_on_replay(tmp_path):
    path = tmp_path / "run.journal"
    with record(path), pytest.raises(ValueError, match="out of stock"):
        fails("out of stock")
    calls.clear()
    with replay(path), pytest.raises(ValueError, match="out of stock"):
        fails("out of stock")
    assert calls == []


def test_changed_tool_arguments_are_a_named_divergence(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        total_of(1.0)
    with pytest.raises(ReplayMiss, match=r"request_changed(.|\n)*1\.0.*2\.0"), replay(path):
        total_of(2.0)


def total_of(price):
    return total([price])


def test_unserializable_result_fails_at_record_time_naming_the_call(tmp_path):
    @agentreplay.tool
    def opaque():
        return object()

    with pytest.raises(UnserializableResult, match="opaque.*object"), record(tmp_path / "run.journal"):
        opaque()


class Status(str, enum.Enum):
    SHIPPED = "shipped"


@pytest.mark.parametrize("value", [(1, 2), {"status": Status.SHIPPED}], ids=["tuple", "str-enum"])
def test_results_must_survive_json_unchanged(tmp_path, value):
    @agentreplay.tool
    def result():
        return value  # would come back as a list / a plain str, which compare equal or not at all

    with pytest.raises(UnserializableResult, match=type(value).__name__), record(tmp_path / "run.journal"):
        result()


class Reply(pydantic.BaseModel):
    text: str
    tokens: int


class FakeCompletions:
    def __init__(self):
        self.hits = 0

    async def create(self, **kwargs):
        self.hits += 1
        return Reply(text=kwargs["prompt"].upper(), tokens=3)


class FakeClient:
    """A hand-rolled SDK the transport cannot see: resources hang off attributes, methods are async."""

    def __init__(self):
        self.completions = FakeCompletions()
        self.name = "fake"

    def with_options(self, **_):
        return self


async def fake_agent(client):
    return await client.with_options(timeout=5).completions.create(prompt="hi")


@pytest.mark.filterwarnings("error::RuntimeWarning")  # the real method's coroutine is closed, never leaked
@pytest.mark.asyncio
async def test_wrapped_client_records_and_replays_without_calling_it(tmp_path):
    path = tmp_path / "run.journal"
    with record(path) as rec:
        client = FakeClient()
        recorded = await fake_agent(rec.wrap(client))
        assert rec.wrap(client).name == "fake"
    replayed_client = FakeClient()
    with pytest.warns(RetryFidelityUnavailable), replay(path) as rec:
        replayed = await fake_agent(rec.wrap(replayed_client))
    assert replayed == recorded and type(replayed) is Reply and replayed_client.completions.hits == 0
    gc.collect()
    assert rec.report().unconsumed == []


@pytest.mark.asyncio
async def test_wrapped_events_are_marked_wrap_provenance(tmp_path):
    chat = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m", "choices": []}
    network = httpx2.MockTransport(lambda r: httpx2.Response(200, json=chat))
    path = tmp_path / "run.journal"

    def client():
        return openai.AsyncOpenAI(api_key="k", http_client=httpx2.AsyncClient(transport=network))

    with record(path) as rec:
        recorded = await rec.wrap(client()).chat.completions.create(model="m", messages=[])
    with Journal.open(path) as journal:
        events = [e for e in journal.events() if e.kind not in ("TIME", "RAND")]
    # the wrapped call's own HTTP request is its inner work, not a second event
    assert [(e.kind, e.provenance) for e in events] == [("LLM", "wrap")]
    with pytest.warns(RetryFidelityUnavailable, match="retries"), replay(path) as rec:
        replayed = await rec.wrap(client()).chat.completions.create(model="m", messages=[])
    assert replayed == recorded and type(replayed) is type(recorded)


@pytest.mark.asyncio
async def test_wrap_journal_replayed_under_transport_warns_retries_opaque(tmp_path):  # Review Focus
    path = tmp_path / "run.journal"
    with record(path) as rec:
        await fake_agent(rec.wrap(FakeClient()))
    with pytest.warns(RetryFidelityUnavailable, match="completions.create"), replay(path) as rec:
        await fake_agent(rec.wrap(FakeClient()))


def test_tool_only_journals_do_not_warn_about_retries(tmp_path, recwarn):
    path = tmp_path / "run.journal"
    with record(path):
        total([1.0])
    with replay(path):
        total([1.0])
    assert not [w for w in recwarn if issubclass(w.category, RetryFidelityUnavailable)]


@pytest.mark.asyncio
async def test_a_result_type_whose_module_is_not_loaded_is_refused_not_imported(tmp_path, monkeypatch):
    module = types.ModuleType("transient_models")
    exec("import pydantic\nclass Order(pydantic.BaseModel):\n    id: str\n", module.__dict__)
    monkeypatch.setitem(sys.modules, "transient_models", module)

    @agentreplay.tool
    def get_order():
        return module.Order(id="o1")

    path = tmp_path / "run.journal"
    with record(path):
        get_order()
    monkeypatch.delitem(sys.modules, "transient_models")
    with pytest.raises(UntrustedResultType, match="transient_models"), replay(path):
        get_order()
    assert "transient_models" not in sys.modules
