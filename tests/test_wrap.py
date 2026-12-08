import enum
import gc
import json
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


CHAT = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}]}


def openai_client(handler=lambda r: httpx2.Response(200, json=CHAT)):
    network = httpx2.MockTransport(handler)
    return openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=httpx2.AsyncClient(transport=network))


async def two_turns(client):
    messages = [{"role": "user", "content": "q"}]
    first = await client.chat.completions.create(model="m", messages=messages)
    messages.append(first.choices[0].message.to_dict())  # replayed fields must be the recorded ones exactly
    await client.chat.completions.create(model="m", messages=messages)
    return first


@pytest.mark.asyncio
async def test_replayed_models_keep_which_fields_were_set(tmp_path):
    path = tmp_path / "run.journal"
    with record(path) as rec:
        recorded = await two_turns(rec.wrap(openai_client()))
    with pytest.warns(RetryFidelityUnavailable), replay(path) as rec:
        replayed = await two_turns(rec.wrap(openai_client()))
    assert replayed.model_dump(exclude_unset=True) == recorded.model_dump(exclude_unset=True)


@pytest.mark.asyncio
async def test_paginators_are_left_to_the_transport(tmp_path):
    page = {"object": "list", "data": [{"id": "m1", "object": "model", "created": 0, "owned_by": "o"}]}

    async def models(client):
        listed = [m.id async for m in client.models.list()]
        return listed, (await client.models.list()).data[0].id

    path = tmp_path / "run.journal"
    with record(path) as rec:
        recorded = await models(rec.wrap(openai_client(lambda r: httpx2.Response(200, json=page))))
    with replay(path) as rec:
        assert await models(rec.wrap(openai_client())) == recorded == (["m1"], "m1")
    assert rec.report().unconsumed == []


@pytest.mark.asyncio
async def test_a_recorded_sdk_status_error_is_reraised_as_its_own_type(tmp_path):
    def limited(request):
        return httpx2.Response(429, json={"error": {"message": "slow down", "type": "rate_limit"}})

    async def guarded(client):
        try:
            await client.chat.completions.create(model="m", messages=[])
        except openai.RateLimitError as exc:
            return "fallback", exc.status_code

    path = tmp_path / "run.journal"
    with record(path) as rec:
        recorded = await guarded(rec.wrap(openai_client(limited)))
    with pytest.warns(RetryFidelityUnavailable), replay(path) as rec:
        assert await guarded(rec.wrap(openai_client())) == recorded == ("fallback", 429)


@agentreplay.tool
def inner(x):
    return x + 1


@agentreplay.tool
def outer(x):
    return inner(x) * 2  # a tool calling a tool: the inner one is the outer one's work


def test_a_boundary_inside_a_boundary_is_its_inner_work(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        assert outer(1) == 4
    with Journal.open(path) as journal:
        assert [e.call_id.split(":")[1].split("+")[0] for e in journal.events() if e.kind == "TOOL"] == [
            "test_a_boundary_inside_a_boundary_is_its_inner_work"
        ]
    with replay(path):
        assert outer(1) == 4


@pytest.mark.parametrize(
    "qualified",
    ["openai:chat.completions.X", "openai.pagination:AsyncPage[Model]", "builtins:eval", "openai:missing"],
)
def test_decoding_only_looks_names_up_never_runs_code(qualified, monkeypatch):
    import openai as module

    monkeypatch.setattr(module, "_client", None)
    with pytest.raises(UntrustedResultType):
        agentreplay.wrap._decode({"model": qualified, "data": {}})
    assert module._client is None  # openai's module __getattr__ would have built a default client


def test_a_result_type_replay_could_not_find_fails_at_record_time(tmp_path):
    @agentreplay.tool
    def generic():
        return openai.pagination.AsyncPage[openai.types.Model](data=[], object="list")

    with pytest.raises(UnserializableResult, match="AsyncPage"), record(tmp_path / "run.journal"):
        generic()


def test_set_arguments_are_keyed_independently_of_hash_order(tmp_path):
    @agentreplay.tool
    def tags(names, by_key):
        return len(names)

    path = tmp_path / "run.journal"
    with record(path):
        tags({"b", "a", "c"}, {1: "x", "k": "y"})  # mixed key types must not break the call
    with Journal.open(path) as journal:
        [event] = [e for e in journal.events() if e.kind == "TOOL"]
    body = (path.parent / "run.journal.blobs" / event.request_blob).read_bytes().partition(b"\n")[2]
    assert json.loads(body)["args"][0] == ["'a'", "'b'", "'c'"]


def drawn_then_total(extra_draws):
    import random

    for _ in range(extra_draws):
        random.random()
    return total([1.0])


def test_wrapped_calls_are_checked_for_rng_drift(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        drawn_then_total(0)
    with pytest.raises(ReplayMiss, match="rng_drift"), replay(path):
        drawn_then_total(1)
