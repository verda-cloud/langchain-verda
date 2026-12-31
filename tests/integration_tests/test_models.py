"""Explicitly enabled tests that call billable Verda endpoints."""
import asyncio
import os
import secrets

import pytest
from langchain_core.messages import ToolMessage

from langchain_verda import ChatVerda

pytestmark = pytest.mark.skipif(os.getenv("VERDA_LIVE_TESTS") != "1", reason="live tests disabled")


@pytest.fixture(params=["kimi-k3-1-pro", "kimi-k3-2-flash", "deepseek-4-1-flash-1214", "glm-5-4", "qwen4-max"])
def model(request):
    return ChatVerda(model=request.param)


def test_agent_tool_loop(model):
    from deepagents import create_deep_agent

    def inventory_code() -> str:
        """Return the current inventory verification code."""
        return secrets.token_hex(6)

    agent = create_deep_agent(model=model, tools=[inventory_code])
    result = agent.invoke({"messages": [{"role": "user", "content":
        "Call inventory_code and reply with its exact return value."}]})
    messages = result["messages"]
    codes = [msg.content for msg in messages if isinstance(msg, ToolMessage) and msg.name == "inventory_code"]
    assert codes and codes[-1] in messages[-1].text


def test_live_stream_and_async(model):
    prompt = "Reply with the word apple."
    def check(chunks):
        assert chunks
        assert "apple" in "".join(chunk.text for chunk in chunks).lower()
        assert any((chunk.usage_metadata or {}).get("total_tokens", 0) > 0 for chunk in chunks)

    check(list(model.stream(prompt)))

    async def run():
        assert "apple" in (await model.ainvoke(prompt)).text.lower()
        check([chunk async for chunk in model.astream(prompt)])
    asyncio.run(run())
