"""Replay a synthetic Verda-format SSE exchange via the real SDK transport."""
import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from langchain_verda import ChatVerda


def inventory(sku: str) -> str:
    """Return inventory for the given SKU."""
    return sku


def stream_reply(request):
    payload = json.loads(request.content)
    assert payload["stream_options"]["include_usage"]
    assert payload["tools"][0]["function"]["name"] == "inventory"
    first = {"index": 0, "id": "call-1", "type": "function",
             "function": {"name": "inventory", "arguments": '{"sku":'}}
    last = {"index": 0, "function": {"arguments": '"A"}'}}
    deltas = [
        {"role": "assistant", "reasoning_content": "Look "},
        {"reasoning_content": "up."},
        {"tool_calls": [first]},
        {"tool_calls": [last]},
    ]
    base = {"object": "chat.completion.chunk", "id": "r", "model": payload["model"], "created": 1}
    frames = []
    for index, delta in enumerate(deltas):
        finish = "tool_calls" if index == len(deltas) - 1 else None
        frames.append(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}]))
    frames.append(dict(base, choices=[], usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}))
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          text=body + "data: [DONE]\n\n")


def check_chunks(chunks):
    message = chunks[0]
    for chunk in chunks[1:]:
        message += chunk
    assert message.additional_kwargs["reasoning_content"] == "Look up."
    assert message.text == ""
    call, = message.tool_calls
    assert (call["name"], call["args"], call["id"]) == ("inventory", {"sku": "A"}, "call-1")
    assert message.usage_metadata["total_tokens"] == 8
    assert message.response_metadata["model_provider"] == "verda"


def test_stream():
    with httpx.Client(transport=httpx.MockTransport(stream_reply)) as client:
        model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=client)
        check_chunks(list(model.bind_tools([inventory]).stream("Check inventory")))


def test_astream():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(stream_reply)) as client:
            model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_async_client=client)
            check_chunks([chunk async for chunk in model.bind_tools([inventory]).astream("Check inventory")])
    asyncio.run(run())


@pytest.mark.parametrize("provider,expected", [("verda", True), (None, True), ("fireworks", False)])
def test_history_origin(provider, expected):
    def reply(request):
        history = json.loads(request.content)["messages"][0]
        assert ("reasoning_content" in history) == expected
        if expected:
            assert history["reasoning_content"] == "Previous reasoning"
        return httpx.Response(200, json={
            "id": "r", "created": 1, "model": "kimi-k3-1-pro", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})

    metadata = {"model_provider": provider} if provider else {}
    history = AIMessage(content="Previous answer", response_metadata=metadata,
                        additional_kwargs={"reasoning_content": "Previous reasoning"})
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=client)
        assert model.invoke([history, HumanMessage(content="Continue")]).response_metadata["model_provider"] == "verda"


def v1_stream_reply(request):
    """Reasoning, then text, then a tool call: the order Kimi streams in."""
    base = {"object": "chat.completion.chunk", "id": "r", "model": "kimi-k3-1-pro", "created": 1}
    deltas = [
        {"role": "assistant", "reasoning_content": "Look "},
        {"reasoning_content": "up."},
        {"content": "Checking."},
        {"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                         "function": {"name": "inventory", "arguments": '{"sku":'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"A"}'}}]},
    ]
    frames = [dict(base, choices=[{"index": 0, "delta": d, "finish_reason": None}]) for d in deltas]
    frames.append(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]))
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          text=body + "data: [DONE]\n\n")


def check_v1_blocks(chunks):
    message = chunks[0]
    for chunk in chunks[1:]:
        message += chunk
    blocks = message.content_blocks
    assert [block["type"] for block in blocks] == ["reasoning", "text", "tool_call"]
    assert blocks[0]["reasoning"] == "Look up."
    assert blocks[1]["text"] == "Checking."
    assert (blocks[2]["name"], blocks[2]["args"], blocks[2]["id"]) == ("inventory", {"sku": "A"}, "call-1")


def test_stream_v1_reasoning_does_not_swallow_tool_call():
    with httpx.Client(transport=httpx.MockTransport(v1_stream_reply)) as client:
        model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=client, output_version="v1")
        check_v1_blocks(list(model.bind_tools([inventory]).stream("Check inventory")))


def test_astream_v1_reasoning_does_not_swallow_tool_call():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(v1_stream_reply)) as client:
            model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_async_client=client,
                              output_version="v1")
            check_v1_blocks([chunk async for chunk in model.bind_tools([inventory]).astream("Check inventory")])
    asyncio.run(run())
