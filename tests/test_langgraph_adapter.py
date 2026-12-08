import dataclasses
import json
import os
import sys
import textwrap
import time
import uuid

import ormsgpack
import pydantic
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send

from agentreplay import UntrustedResultType, record, replay
from agentreplay.adapters.langchain_tools import (
    UnserializableToolResult,
    decode_result,
    install_tool_adapter,
    uninstall_tool_adapter,
)
from agentreplay.journal import Journal
from agentreplay.transport import unpack

side_effects = []


class Order(pydantic.BaseModel):
    id: str
    total: float


@dataclasses.dataclass
class Shipment:
    order: Order
    carrier: str


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    side_effects.append(order_id)
    return f"order {order_id}: shipped"


@tool
async def alookup_order(order_id: str) -> str:
    """Look up an order asynchronously."""
    side_effects.append(order_id)
    return f"order {order_id}: shipped"


@tool
def refund(order_id: str) -> str:
    """Refund an order."""
    side_effects.append(order_id)
    raise ToolException(f"order {order_id} is not refundable")


@tool
def stamped(order_id: str) -> str:
    """Reads the clock and draws entropy in its body."""
    side_effects.append(order_id)
    return f"{order_id} at {time.time()} as {uuid.uuid4()}"


@tool(response_format="content_and_artifact")
def with_artifact(order_id: str) -> tuple:
    """Returns content and an artifact."""
    side_effects.append(order_id)
    return "txt", {"raw": 1}


class Custom(BaseTool):
    name: str = "custom"
    description: str = "a hand-written tool"

    def _run(self, order_id: str) -> str:
        side_effects.append(order_id)
        return f"custom {order_id}"


results = {}


@tool
def rich(key: str):
    """Returns whatever results[key] holds."""
    side_effects.append(key)
    return results[key]


@pytest.fixture(autouse=True)
def reset():
    side_effects.clear()
    results.clear()


def graph(tools):
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    return builder.compile()


def asks(name, **args):
    return {"messages": [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])]}


# record and replay go through the same helpers, so library clock reads are keyed to the same call site
def run_graph(tools, request):
    return graph(tools).invoke(request)


async def arun_graph(tools, request):
    return await graph(tools).ainvoke(request)


def invoke(tool_, request):
    return tool_.invoke(request)


def adapter_events(path):
    with Journal.open(path) as journal:
        return [e for e in journal.events() if e.provenance == "adapter"]


@pytest.mark.asyncio
async def test_local_tool_call_is_recorded_as_a_tool_event(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        out = await arun_graph([alookup_order], asks("alookup_order", order_id="8812"))
    assert out["messages"][-1].content == "order 8812: shipped"
    assert [e.kind for e in adapter_events(path)] == ["TOOL"]


@pytest.mark.asyncio
async def test_tool_arguments_and_result_round_trip(tmp_path):
    path = tmp_path / "run.journal"
    with record(path) as rec:
        await arun_graph([alookup_order], asks("alookup_order", order_id="8812"))
        (event,) = adapter_events(path)
        meta, body = unpack(rec.blobs.get(event.request_blob))
    # run_manager and config are LangChain's plumbing, not the tool's input
    assert meta["method"] == "alookup_order" and json.loads(body) == {"args": [], "kwargs": {"order_id": "8812"}}


def test_tool_error_is_recorded_as_exception_outcome(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        with pytest.raises(ToolException):
            invoke(refund, {"order_id": "8812"})
    (event,) = adapter_events(path)
    assert event.outcome == "exception" and "not refundable" in event.error.message
    with replay(path):
        with pytest.raises(ToolException, match="order 8812 is not refundable"):
            invoke(refund, {"order_id": "8812"})
    assert side_effects == ["8812"]


@pytest.mark.asyncio
async def test_replay_serves_the_tool_result_without_executing_the_function(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        recorded = await arun_graph([alookup_order], asks("alookup_order", order_id="8812"))
    side_effects.clear()
    with replay(path) as rec:
        replayed = await arun_graph([alookup_order], asks("alookup_order", order_id="8812"))
    assert side_effects == []
    message = replayed["messages"][-1]
    assert isinstance(message, ToolMessage) and message.content == recorded["messages"][-1].content
    assert rec.report().unconsumed == []


def test_sync_graph_invoke_is_also_short_circuited(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        recorded = run_graph([lookup_order], asks("lookup_order", order_id="8812"))
    side_effects.clear()
    with replay(path):
        replayed = run_graph([lookup_order], asks("lookup_order", order_id="8812"))
    assert side_effects == [] and replayed["messages"][-1].content == recorded["messages"][-1].content


@pytest.mark.asyncio
async def test_sync_tool_called_asynchronously_is_one_event(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        await arun_graph([lookup_order], asks("lookup_order", order_id="8812"))
    assert len(adapter_events(path)) == 1  # BaseTool._arun runs _run in an executor: one boundary, not two
    side_effects.clear()
    with replay(path):
        await arun_graph([lookup_order], asks("lookup_order", order_id="8812"))
    assert side_effects == []


def test_custom_basetool_subclass_is_covered(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        assert run_graph([Custom()], asks("custom", order_id="8812"))["messages"][-1].content == "custom 8812"
    side_effects.clear()
    with replay(path):
        assert run_graph([Custom()], asks("custom", order_id="8812"))["messages"][-1].content == "custom 8812"
    assert side_effects == []


def test_tool_body_clock_and_entropy_are_not_journaled(tmp_path):
    path = tmp_path / "run.journal"
    with record(path):
        recorded = invoke(stamped, {"order_id": "8812"})
    with Journal.open(path) as journal:
        assert not [e for e in journal.events() if "stamped" in e.call_id and e.kind in ("TIME", "RAND")]
    side_effects.clear()
    with replay(path):
        assert invoke(stamped, {"order_id": "8812"}) == recorded
    assert side_effects == []


@pytest.mark.parametrize(
    "result",
    [
        {"a": [1]},
        "text",
        Order(id="8812", total=9.5),
        Command(update={"messages": []}, goto="agent"),
        Command(goto=[Send("agent", {"order": "8812"})]),
        Command(goto=[Send("agent", {"order": "8812"}, timeout=5.0)]),
    ],
    ids=["json", "str", "pydantic", "command", "send", "send-timeout"],
)
def test_rich_tool_results_round_trip(result, tmp_path):
    path = tmp_path / "run.journal"
    results["k"] = result
    with record(path):
        invoke(rich, {"key": "k"})
    side_effects.clear()
    with replay(path):
        replayed = invoke(rich, {"key": "k"})
    assert replayed == result and type(replayed) is type(result) and side_effects == []


def test_content_and_artifact_tuple_is_restored_as_a_tuple(tmp_path):
    path = tmp_path / "run.journal"
    call = {"name": "with_artifact", "args": {"order_id": "8812"}, "id": "call_1", "type": "tool_call"}
    with record(path):
        recorded = invoke(with_artifact, call)
    side_effects.clear()
    with replay(path):
        replayed = invoke(with_artifact, call)
    assert (replayed.content, replayed.artifact) == (recorded.content, recorded.artifact) == ("txt", {"raw": 1})
    assert side_effects == []


@pytest.mark.parametrize("result", [object(), {"pair": (1, 2)}], ids=["object", "nested-tuple"])
def test_unserializable_tool_result_fails_at_record_time_naming_the_tool(result, tmp_path):
    results["k"] = result
    with record(tmp_path / "run.journal"):
        with pytest.raises(UnserializableToolResult, match="rich"):
            invoke(rich, {"key": "k"})
    assert adapter_events(tmp_path / "run.journal") == []


@pytest.fixture
def usertypes(tmp_path, monkeypatch):
    (tmp_path / "usertypes.py").write_text(
        textwrap.dedent(
            """
            import pydantic

            class Order(pydantic.BaseModel):
                id: str
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import usertypes

    yield usertypes
    sys.modules.pop("usertypes", None)


def test_replay_never_imports_a_module_to_decode_a_result(usertypes, tmp_path):
    path = tmp_path / "run.journal"
    results["k"] = usertypes.Order(id="8812")
    with record(path):
        invoke(rich, {"key": "k"})
    del sys.modules["usertypes"]
    with replay(path):
        with pytest.raises(UntrustedResultType, match="usertypes.Order"):
            invoke(rich, {"key": "k"})
    assert "usertypes" not in sys.modules  # refused, not imported, not degraded to dict


def test_nested_user_type_is_restored_not_degraded_to_dict(tmp_path):
    path = tmp_path / "run.journal"
    results["k"] = {"shipment": Shipment(order=Order(id="8812", total=9.5), carrier="ups")}
    with record(path):
        invoke(rich, {"key": "k"})
    with replay(path):
        replayed = invoke(rich, {"key": "k"})
    assert type(replayed["shipment"]) is Shipment and type(replayed["shipment"].order) is Order
    assert replayed == results["k"]


def ext(code, *payload):
    return ormsgpack.packb(ormsgpack.Ext(code, ormsgpack.packb(payload)))


@pytest.mark.parametrize(
    "payload",
    [
        ext(0, "os", "system", "echo pwned"),  # any callable in a loaded module
        ext(1, "subprocess", "Popen", ["echo", "pwned"]),  # a loaded class that is not a value type
        ext(5, __name__, "missing", {}),  # a name the module does not define
    ],
    ids=["function", "class", "missing"],
)
def test_decode_only_rebuilds_value_types(payload, monkeypatch):
    ran = []
    monkeypatch.setattr(os, "system", lambda *a: ran.append(a))
    with pytest.raises(UntrustedResultType):
        decode_result("msgpack", payload, "rich")
    assert ran == []


def test_decode_calls_only_langgraphs_safe_methods(tmp_path):
    victim = tmp_path / "victim"
    victim.touch()
    with pytest.raises(UntrustedResultType):
        decode_result("msgpack", ext(3, "pathlib", "Path", str(victim), "unlink"), "rich")  # a safe type's method
    assert victim.exists()


def test_a_changed_model_raises_instead_of_degrading_to_dict():
    payload = ext(5, __name__, "Order", {"id": "8812"}, "model_validate_json")  # no total
    with pytest.raises(UntrustedResultType, match="could not be rebuilt"):
        decode_result("msgpack", payload, "rich")


def test_uninstall_restores_every_tool_class():
    originals = {cls: dict(cls.__dict__).get("_run") for cls in (BaseTool, type(lookup_order), Custom)}
    install_tool_adapter()
    install_tool_adapter()  # idempotent: never wrapped twice
    assert Custom.__dict__["_run"] is not originals[Custom]
    uninstall_tool_adapter()
    assert {cls: dict(cls.__dict__).get("_run") for cls in originals} == originals
