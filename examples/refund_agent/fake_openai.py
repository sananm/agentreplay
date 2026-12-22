"""A scripted stand-in for the OpenAI API, so the demo can be re-recorded without a key or a bill.

It answers like the real API: a lookup_order call, then one transient 503, then an issue_refund call, then the
final answer. Swap in `openai.AsyncOpenAI()` to record a real run instead.
"""

from __future__ import annotations

import json

import httpx
import openai


def demo_client() -> openai.AsyncOpenAI:
    attempts = {"refund": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        tool_results = [m for m in messages if m["role"] == "tool"]
        order_id = messages[1]["content"].split()[-1]
        if not tool_results:
            return reply(tool_call("lookup_order", {"order_id": order_id}))
        if len(tool_results) == 1:
            attempts["refund"] += 1
            if attempts["refund"] == 1:  # the provider is briefly overloaded; the SDK retries
                return httpx.Response(503, json={"error": {"message": "overloaded", "type": "server_error"}})
            total = json.loads(tool_results[0]["content"])["total"]
            return reply(tool_call("issue_refund", {"order_id": order_id, "amount": total}))
        refund = json.loads(tool_results[1]["content"])
        return reply({"role": "assistant", "content": f"Refunded {refund['amount']} for order {order_id}: {refund['refund_id']}."})

    transport = httpx.MockTransport(handler)
    return openai.AsyncOpenAI(api_key="sk-demo", http_client=httpx.AsyncClient(transport=transport))


def tool_call(name: str, arguments: dict) -> dict:
    call = {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def reply(message: dict) -> httpx.Response:
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    return httpx.Response(200, json={
        "id": "chatcmpl-demo", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })
