# langchain-verda

Use Verda-hosted Kimi K3.1 Pro, Kimi K3.2 Flash, DeepSeek V4.1 Flash, GLM 5.4, and Qwen4-Max models from Python with LangChain's
`ChatVerda` interface. You can call the model directly, stream an answer, or give a
[Deep Agent](https://www.langchain.com/deep-agents) tools to use during a conversation.

## Install

The package requires Python 3.11 or newer.

```bash
uv add langchain-verda
```

Or, with pip:

```bash
pip install langchain-verda
```

## Set up credentials

First, enable a model. In the [Verda console](https://console.verda.com/), open **Inference > Models** and
click **Enable** on the model you want. The Quickstart window opens with a new API key for your project.
Copy it somewhere safe; it's only shown once.

Set the key in your environment:

```bash
export VERDA_INFERENCE_API_KEY="<your-verda-inference-api-key>"
```

## Call a model

```python
from langchain_verda import ChatVerda

chat = ChatVerda(model="kimi-k3-1-pro")
print(chat.invoke("What is prefix caching?").content)
```

The adapter sends calls to `https://inference.verda.com/v1/chat/completions`. Use `ainvoke` for async calls
and `stream` or `astream` for incremental output. Reasoning text is available in
`message.additional_kwargs.get("reasoning_content")`.

## Supported models

| Model                    | Value for `ChatVerda(model=...)` |
| ------------------------ | -------------------------------- |
| Kimi K3.1 Pro            | `kimi-k3-1-pro`                  |
| Kimi K3.2 Flash          | `kimi-k3-2-flash`                |
| DeepSeek V4.1 Flash 1214 | `deepseek-4-1-flash-1214`        |
| GLM 5.4                  | `glm-5-4`                        |
| Qwen4-Max                | `qwen4-max`                      |

## Features

| Model | Stream | Tool calling | Structured output | Multimodal (image input) | Native async | Token usage |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Kimi K3.1 Pro | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Kimi K3.2 Flash | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| DeepSeek V4.1 Flash 1214 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| GLM 5.4 | ✅ | ✅¹ | ✅¹ | ✅ | ✅ | ✅ |
| Qwen4-Max | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

Every model passes LangChain's [standard integration tests](tests/integration_tests/test_live_standard.py)
(`langchain-tests` 1.2.0) for each feature in the table, including structured output and image input, and has
been tested with tool calling through LangChain's Deep Agents harness. Known model limitations are marked, with
reasons, in the test file. See
[Structured output](#structured-output) and [Send an image](#send-an-image) for examples.

¹ GLM 5.4 doesn't support forced tool calls. Setting `tool_choice` to `"any"`, `"required"` or a specific tool
name returns an HTTP 400 error; use `"auto"` (the default) or `"none"`. For the same reason,
`with_structured_output()` on GLM 5.4 works with Pydantic v2 models and JSON schemas (the default `json_schema`
method), but not with `method="function_calling"` or Pydantic v1 models, which LangChain sends as forced tool
calls. Kimi K3.1 Pro, Kimi K3.2 Flash, DeepSeek V4.1 Flash and Qwen4-Max support forced tool calls.

## Stream an answer

```python
from langchain_verda import ChatVerda

chat = ChatVerda(model="deepseek-4-1-flash-1214")
for chunk in chat.stream("What's the best viewpoint in Helsinki?"):
    print(chunk.text, end="", flush=True)
print()
```

For async applications, use `await chat.ainvoke(...)` or iterate over `chat.astream(...)` with `async for`.

## Send an image

Pass images as base64 content blocks alongside your text:

```python
import base64

from langchain_verda import ChatVerda

with open("photo.jpg", "rb") as f:
    image = base64.b64encode(f.read()).decode()

chat = ChatVerda(model="glm-5-4")
reply = chat.invoke([
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image in one sentence."},
            {"type": "image", "base64": image, "mime_type": "image/jpeg"},
        ],
    }
])
print(reply.text)
```

## Structured output

Use `with_structured_output()` with a Pydantic model or a JSON schema to get typed results:

```python
from pydantic import BaseModel

from langchain_verda import ChatVerda


class City(BaseModel):
    name: str
    country: str
    population: int


chat = ChatVerda(model="kimi-k3-1-pro")
city = chat.with_structured_output(City).invoke("Tell me about Helsinki.")
print(city)  # name='Helsinki' country='Finland' population=...
```

This uses the default `json_schema` method, which works on all five models.

## Deep Agents

Install the optional dependency with `uv add 'langchain-verda[agents]'` or
`pip install 'langchain-verda[agents]'`.
The following example invokes the live model and incurs inference charges.

```python
from deepagents import create_deep_agent
from langchain_verda import ChatVerda

def stock_count() -> int:
    """Return the current number of items in stock."""
    return 42

agent = create_deep_agent(model=ChatVerda(model="glm-5-4"), tools=[stock_count])
result = agent.invoke({"messages": [{"role": "user", "content": "Use stock_count to check inventory."}]})
print(result["messages"][-1].content)
```

## Saving model configuration

To restore a chat model, save its model ID and settings and create a new `ChatVerda` instance. Supply
credentials through the environment. LangChain constructor serialization (`dumpd` / `load`) is not
supported in this alpha.

## Development

Development uses [uv](https://docs.astral.sh/uv/). From the repository root, run the offline suite and the
linter:

```bash
make test
make lint
```

`uv run` creates `.venv` and installs the locked dependencies from `uv.lock` on first use.

The unit tests in `tests/unit_tests` run with network access blocked. They cover tool-call round trips,
streamed tool arguments, usage metadata, reasoning history, and LangChain's standard chat model unit tests.
Run `make check_versions` to repeat them against the declared minimum and newest compatible 1.x version of
`langchain-openai`.

### Integration tests

The integration tests in `tests/integration_tests` call Verda endpoints and are billable. They need all
five models enabled and `VERDA_INFERENCE_API_KEY` set. This runs the smoke tests, then LangChain's standard
integration suite against each model:

```bash
make integration_test
```

To test a single model, run `make integration_test MODELS=glm-5-4`.

## License

MIT. See [LICENSE](LICENSE).
