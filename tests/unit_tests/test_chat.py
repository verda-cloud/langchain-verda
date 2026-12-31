import json
import warnings

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from langchain_verda import ChatVerda


@pytest.mark.parametrize("model_id", ["kimi-k3-1-pro", "kimi-k3-2-flash", "deepseek-4-1-flash-1214", "glm-5-4", "qwen4-max"])
def test_tool_round_trip(monkeypatch, model_id):
    monkeypatch.setenv("VERDA_INFERENCE_API_KEY", "test-verda")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    def respond(request):
        assert str(request.url) == "https://inference.verda.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-verda"
        body = json.loads(request.content)
        assert body["model"] == model_id
        assert body["tools"][0]["function"]["name"] == "lookup"
        if len(body["messages"]) == 1:
            message = {"role": "assistant", "content": None, "reasoning_content": "Check.",
                       "tool_calls": [{"id": "c1", "type": "function",
                                       "function": {"name": "lookup", "arguments": "{}"}}]}
            finish = "tool_calls"
        else:
            assert body["messages"][1]["reasoning_content"] == "Check."
            assert body["messages"][2]["tool_call_id"] == "c1"
            message = {"role": "assistant", "content": "Done"}
            finish = "stop"
        return httpx.Response(200, json={"id": "r1", "object": "chat.completion",
            "created": 1, "model": model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}]})

    def lookup() -> str:
        """Look up the current value."""
        return "42"

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chat = ChatVerda(model=model_id, http_client=client).bind_tools([lookup])
        question = HumanMessage(content="Look it up")
        answer = chat.invoke([question])
        call, = answer.tool_calls
        assert call["name"] == "lookup"
        result = ToolMessage(content=lookup(), tool_call_id=call["id"])
        assert chat.invoke([question, answer, result]).content == "Done"


def test_openai_organization_not_forwarded(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-from-env")
    monkeypatch.setenv("OPENAI_ORGANIZATION", "org-legacy")

    def respond(request):
        assert "openai-organization" not in request.headers
        return httpx.Response(200, json={"id": "r", "object": "chat.completion",
            "created": 1, "model": "glm-5-4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chat = ChatVerda(model="glm-5-4", api_key="test", http_client=client)
        assert chat.openai_organization is None
        assert chat.invoke("Hi").content == "ok"


def test_verda_metadata_list_no_warning():
    """Verda returns a list for top-level `metadata`, where OpenAI's schema expects a dict."""
    def respond(request):
        return httpx.Response(200, json={"id": "r", "object": "chat.completion",
            "created": 1, "model": "glm-5-4",
            "metadata": [{"version": "default", "start": 0, "end": 24}],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok",
                                                 "reasoning_content": "Think."},
                         "finish_reason": "stop"}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chat = ChatVerda(model="glm-5-4", api_key="test", http_client=client)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            answer = chat.invoke("Hi")
    assert answer.content == "ok"
    assert answer.additional_kwargs["reasoning_content"] == "Think."


def test_explicit_organization_rejected():
    with pytest.raises(ValueError):
        ChatVerda(model="glm-5-4", api_key="test", organization="org-x")
