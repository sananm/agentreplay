"""A refund agent: an OpenAI tool-calling loop in LangGraph, with two local tools.

The model looks up the order, decides on a refund and issues it. The system prompt carries the current time,
as real agents' prompts often do.
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, TypedDict

import openai
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

ORDERS = {"8812": {"total": 42.0, "status": "delivered", "reason": "arrived damaged"}}
REFUNDS: list[dict] = []  # the payments side effect: a replayed run must not add to it


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order by id."""
    return ORDERS[order_id]


@tool
def issue_refund(order_id: str, amount: float) -> dict:
    """Refund an order. Moves real money."""
    REFUNDS.append({"order_id": order_id, "amount": amount})
    return {"refund_id": f"r_{98 + len(REFUNDS)}", "amount": amount}


TOOLS = {t.name: t for t in (lookup_order, issue_refund)}
SCHEMAS = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                             "parameters": t.args_schema.model_json_schema()}} for t in TOOLS.values()]


class State(TypedDict):
    messages: Annotated[list[dict], operator.add]


@dataclass
class Result:
    answer: str
    refund_id: str | None


def build(client: openai.AsyncOpenAI):
    async def model(state: State) -> dict:
        reply = await client.chat.completions.create(model="gpt-4o-mini", messages=state["messages"], tools=SCHEMAS)
        return {"messages": [reply.choices[0].message.model_dump(exclude_none=True)]}

    async def tools(state: State) -> dict:
        results = []
        for call in state["messages"][-1]["tool_calls"]:
            output = await TOOLS[call["function"]["name"]].ainvoke(json.loads(call["function"]["arguments"]))
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(output)})
        return {"messages": results}

    def next_step(state: State) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else END

    graph = StateGraph(State)
    graph.add_node("model", model)
    graph.add_node("tools", tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", next_step)
    graph.add_edge("tools", "model")
    return graph.compile()


async def run_agent(request: str, client: openai.AsyncOpenAI | None = None) -> Result:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    system = {"role": "system", "content": f"You handle refunds. Refund delivered orders that arrived damaged. Now: {now}"}
    state = await build(client or openai.AsyncOpenAI()).ainvoke({"messages": [system, {"role": "user", "content": request}]})
    refunds = [json.loads(m["content"]) for m in state["messages"] if m["role"] == "tool" and "refund_id" in m["content"]]
    return Result(answer=state["messages"][-1]["content"], refund_id=refunds[-1]["refund_id"] if refunds else None)
