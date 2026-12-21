"""Chat Completions adapter for Verda Inference."""

import os
from collections.abc import AsyncIterator, Iterator
from contextvars import ContextVar
from typing import Any, Literal, Self

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr, model_validator


def _inference_key() -> SecretStr:
    key = os.environ.get("VERDA_INFERENCE_API_KEY")
    if not key:
        raise ValueError("Set VERDA_INFERENCE_API_KEY or pass api_key to ChatVerda.")
    return SecretStr(key)


_INDEX_PREFIX = {"reasoning": "lc_rs", "text": "lc_txt"}
_TOOL_CALL_TYPES = ("tool_call", "invalid_tool_call", "tool_call_chunk")


class _StreamBlockIndexer:
    """Give v1 content blocks string indexes across one stream.

    In v1 streaming, langchain-core numbers blocks that have no index 0, 1, 2...
    Tool-call chunks keep the integer index from the API, so a reasoning or text
    block numbered 0 collides with the first tool call and the two merge into one
    block, dropping the tool call from `content_blocks`. String indexes cannot
    collide with the integer tool-call indexes.

    A new index starts each time the block type changes (`lc_rs_0`, `lc_txt_1`,
    `lc_rs_2`...), so only consecutive chunks of the same type merge and separate
    segments keep their order.
    """

    def __init__(self) -> None:
        self._last_type: str | None = None
        self._segment = -1

    def _index_for(self, block_type: str) -> str:
        if block_type != self._last_type:
            self._segment += 1
            self._last_type = block_type
        return f"{_INDEX_PREFIX[block_type]}_{self._segment}"

    def blocks(self, message) -> list:
        """Return a streamed chunk's v1 content blocks, indexed for merging.

        While tool calls are still streaming in as chunks, complete tool-call blocks
        are replaced by `tool_call_chunk` blocks built from `message.tool_call_chunks`
        (as langchain-core does); they merge into the final `tool_call` once the
        stream ends.
        """
        blocks = []
        for block in message.content_blocks:
            block_type = block.get("type")
            if block_type in _TOOL_CALL_TYPES and message.tool_call_chunks:
                continue  # rebuilt from tool_call_chunks below
            if block_type in _INDEX_PREFIX:
                if "index" not in block:
                    block = {**block, "index": self._index_for(block_type)}
            else:
                self._last_type = block_type
            blocks.append(block)
        for tool_call_chunk in message.tool_call_chunks:
            block = {
                "type": "tool_call_chunk",
                "id": tool_call_chunk.get("id"),
                "name": tool_call_chunk.get("name"),
                "args": tool_call_chunk.get("args"),
            }
            if tool_call_chunk.get("index") is not None:
                block["index"] = tool_call_chunk["index"]
            blocks.append(block)
            self._last_type = "tool_call_chunk"
        return blocks


# The indexer for the stream being read. It is set only while the inner stream
# makes one step, so streams read in turn on the same thread don't share it.
_STREAM_INDEXER: ContextVar[_StreamBlockIndexer | None] = ContextVar("verda_stream_indexer", default=None)


class ChatVerda(ChatOpenAI):
    """Use a Verda model by its catalog ID."""

    model_name: str = Field(alias="model", min_length=1)
    openai_api_key: SecretStr = Field(alias="api_key", default_factory=_inference_key)
    openai_api_base: str = Field(default="https://inference.verda.com/v1", alias="base_url")
    use_responses_api: Literal[False] = False
    n: Literal[1] = 1
    stream_usage: bool = True
    openai_organization: None = Field(default=None, alias="organization")

    @model_validator(mode="after")
    def _drop_openai_organization(self) -> Self:
        """Never forward OPENAI_ORG_ID from the environment to Verda."""
        self.openai_organization = None
        for client in (self.root_client, self.root_async_client):
            if client is not None:
                client.organization = None
        return self

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Verda has no registered LangChain constructor for model reloads."""
        return False

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"openai_api_key": "VERDA_INFERENCE_API_KEY"}

    @property
    def _llm_type(self) -> str:
        return "verda-chat"

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "verda"
        return params

    def _create_chat_result(self, response, generation_info=None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        # Verda's response fields don't always match OpenAI's types (e.g. `metadata`
        # is a list), so dump without serializer warnings, as langchain-openai does.
        data = (
            response
            if isinstance(response, dict)
            else response.model_dump(exclude={"choices": {"__all__": {"message": {"parsed"}}}}, warnings=False)
        )
        for generation, choice in zip(result.generations, data.get("choices", [])):
            generation.message.response_metadata["model_provider"] = "verda"
            reasoning = choice["message"].get("reasoning_content")
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(self, chunk, *args, **kwargs):
        generation = super()._convert_chunk_to_generation_chunk(chunk, *args, **kwargs)
        choices = chunk.get("choices") or []
        if generation:
            generation.message.response_metadata["model_provider"] = "verda"
        if generation and choices:
            reasoning = (choices[0].get("delta") or {}).get("reasoning_content")
            if reasoning is not None:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        if generation and self.output_version == "v1":
            indexer = _STREAM_INDEXER.get() or _StreamBlockIndexer()
            generation.message.content = indexer.blocks(generation.message)
            # Mark the content as already converted (newer langchain-openai does this
            # itself), so langchain-core doesn't convert it again and duplicate tool calls.
            generation.message.response_metadata["output_version"] = "v1"
        return generation

    def _stream(self, *args, **kwargs) -> Iterator[ChatGenerationChunk]:
        indexer = _StreamBlockIndexer()
        chunks = super()._stream(*args, **kwargs)
        try:
            while True:
                token = _STREAM_INDEXER.set(indexer)
                try:
                    chunk = next(chunks)
                except StopIteration:
                    return
                finally:
                    _STREAM_INDEXER.reset(token)
                yield chunk
        finally:
            chunks.close()

    async def _astream(self, *args, **kwargs) -> AsyncIterator[ChatGenerationChunk]:
        indexer = _StreamBlockIndexer()
        chunks = super()._astream(*args, **kwargs)
        try:
            while True:
                token = _STREAM_INDEXER.set(indexer)
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    return
                finally:
                    _STREAM_INDEXER.reset(token)
                yield chunk
        finally:
            await chunks.aclose()

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict[str, Any]:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for message, wire in zip(messages, payload["messages"]):
            if isinstance(message, AIMessage):
                reasoning = message.additional_kwargs.get("reasoning_content")
                provider = message.response_metadata.get("model_provider")
                if provider in (None, "verda") and isinstance(reasoning, str):
                    wire["reasoning_content"] = reasoning
                else:
                    wire.pop("reasoning_content", None)
        if "max_completion_tokens" in payload:
            payload["max_tokens"] = payload.pop("max_completion_tokens")
        return payload
