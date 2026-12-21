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


def sse_reply(deltas):
    """Return a transport handler that streams `deltas` as Verda SSE frames."""
    def reply(request):
        base = {"object": "chat.completion.chunk", "id": "r", "model": "kimi-k3-1-pro", "created": 1}
        frames = [dict(base, choices=[{"index": 0, "delta": d, "finish_reason": None}]) for d in deltas]
        finish = "tool_calls" if any("tool_calls" in d for d in deltas) else "stop"
        frames.append(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}]))
        body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              text=body + "data: [DONE]\n\n")
    return reply


def tool_call_delta(arguments, **start):
    """A tool-call delta; pass id and name for the first fragment of a call."""
    call = {"index": 0, "function": {"arguments": arguments}}
    if start:
        call.update(id=start["id"], type="function")
        call["function"]["name"] = start["name"]
    return {"tool_calls": [call]}


# Reasoning, then text, then a tool call: the order Kimi streams in.
v1_stream_reply = sse_reply([
    {"role": "assistant", "reasoning_content": "Look "},
    {"reasoning_content": "up."},
    {"content": "Checking."},
    tool_call_delta('{"sku":', id="call-1", name="inventory"),
    tool_call_delta('"A"}'),
])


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


TOOL_CALL = ("tool_call", "inventory", {"sku": "A"}, "call-1")

V1_STREAM_CASES = {
    "text and tool call in one delta": (
        [{"role": "assistant", "reasoning_content": "R"},
         {"content": "T", **tool_call_delta('{"sku":"A"}', id="call-1", name="inventory")}],
        [("reasoning", "R"), ("text", "T"), TOOL_CALL],
    ),
    "text with first argument fragment": (
        [{"role": "assistant", "reasoning_content": "R"},
         {"content": "T", **tool_call_delta('{"sku":', id="call-1", name="inventory")},
         tool_call_delta('"A"}')],
        [("reasoning", "R"), ("text", "T"), TOOL_CALL],
    ),
    "alternating reasoning and text": (
        [{"role": "assistant", "reasoning_content": "R1"}, {"content": "T1"},
         {"reasoning_content": "R2"}, {"content": "T2"}],
        [("reasoning", "R1"), ("text", "T1"), ("reasoning", "R2"), ("text", "T2")],
    ),
    "text around a tool call": (
        [{"role": "assistant", "content": "T1"},
         tool_call_delta('{"sku":"A"}', id="call-1", name="inventory"),
         {"content": "T2"}],
        [("text", "T1"), TOOL_CALL, ("text", "T2")],
    ),
}


def summarize_blocks(chunks):
    message = chunks[0]
    for chunk in chunks[1:]:
        message += chunk
    assert [(c["name"], c["args"]) for c in message.tool_calls] in ([], [("inventory", {"sku": "A"})])
    summary = []
    for block in message.content_blocks:
        if block["type"] == "tool_call":
            summary.append((block["type"], block["name"], block["args"], block["id"]))
        else:
            summary.append((block["type"], block.get("text", block.get("reasoning"))))
    return summary


@pytest.mark.parametrize("deltas, expected", V1_STREAM_CASES.values(), ids=V1_STREAM_CASES.keys())
def test_stream_v1_block_order(deltas, expected):
    with httpx.Client(transport=httpx.MockTransport(sse_reply(deltas))) as client:
        model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=client, output_version="v1")
        assert summarize_blocks(list(model.bind_tools([inventory]).stream("Check inventory"))) == expected


@pytest.mark.parametrize("deltas, expected", V1_STREAM_CASES.values(), ids=V1_STREAM_CASES.keys())
def test_astream_v1_block_order(deltas, expected):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(sse_reply(deltas))) as client:
            model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_async_client=client,
                              output_version="v1")
            return [chunk async for chunk in model.bind_tools([inventory]).astream("Check inventory")]
    assert summarize_blocks(asyncio.run(run())) == expected


def test_interleaved_streams_keep_separate_indexes():
    """Two streams read in turn on one thread must not share block indexes.

    With shared state, the text from stream b would come between "R" and "S" and
    split stream a's reasoning into two blocks.
    """
    a_deltas = [{"role": "assistant", "reasoning_content": "R"}, {"reasoning_content": "S"}, {"content": "T"}]
    b_deltas = [{"role": "assistant", "content": "X"}, {"content": "Y"}, {"content": "Z"}]
    with (httpx.Client(transport=httpx.MockTransport(sse_reply(a_deltas))) as a_client,
          httpx.Client(transport=httpx.MockTransport(sse_reply(b_deltas))) as b_client):
        a_model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=a_client, output_version="v1")
        b_model = ChatVerda(model="kimi-k3-1-pro", api_key="test", http_client=b_client, output_version="v1")
        a_chunks, b_chunks = [], []
        for a, b in zip(a_model.stream("a"), b_model.stream("b")):
            a_chunks.append(a)
            b_chunks.append(b)
    assert summarize_blocks(a_chunks) == [("reasoning", "RS"), ("text", "T")]
    assert summarize_blocks(b_chunks) == [("text", "XYZ")]
