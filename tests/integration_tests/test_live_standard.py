import os

import pytest
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_verda import ChatVerda

_MODEL = os.environ.get("VERDA_TEST_MODEL", "kimi-k3-1-pro")
_GLM = _MODEL == "glm-5-4"
_GLM_NO_FORCED_TOOLS = "GLM 5.4 doesn't support forced tool calls (HTTP 400)."


@pytest.mark.skipif(os.getenv("VERDA_LIVE_TESTS") != "1", reason="live tests disabled")
class TestVerdaLiveStandard(ChatModelIntegrationTests):
    @property
    def chat_model_class(self):
        return ChatVerda

    @property
    def chat_model_params(self):
        return {
            "model": _MODEL,
            # These tests check the integration, not answer quality: keep calls short and
            # fail fast instead of the OpenAI client's default 600 s timeout x 3 attempts.
            "reasoning_effort": "low",
            "timeout": 120,
            "max_retries": 1,
        }

    @pytest.mark.xfail(
        _MODEL == "kimi-k3-1-pro",
        reason=(
            "Server-side: Kimi K3.1 Pro can take minutes to answer the first forced tool call "
            "whose schema has numeric range limits (magic_function's input bounds), then is fast "
            "once cached. Reported to the Verda Inference team."
        ),
        strict=False,
    )
    def test_tool_choice(self, model):
        super().test_tool_choice(model)

    # GLM 5.4 rejects forced tool calls with HTTP 400. These tests always force one, so they
    # are marked as expected failures for GLM and not run (run=False avoids a billed 400).
    @pytest.mark.xfail(_GLM, reason=_GLM_NO_FORCED_TOOLS + " This test always forces one.", run=False)
    def test_structured_few_shot_examples(self, model, my_adder_tool):
        super().test_structured_few_shot_examples(model, my_adder_tool)

    @pytest.mark.xfail(_GLM, reason=_GLM_NO_FORCED_TOOLS + " This test forces a tool call.", run=False)
    def test_unicode_tool_call_integration(self, model, *, tool_choice=None, force_tool_call=True):
        super().test_unicode_tool_call_integration(
            model, tool_choice=tool_choice, force_tool_call=force_tool_call
        )

    @pytest.mark.xfail(
        _GLM,
        reason=_GLM_NO_FORCED_TOOLS + " langchain-openai switches Pydantic v1 schemas to "
        "method='function_calling', which forces a tool call.",
        run=False,
    )
    def test_structured_output_pydantic_2_v1(self, model):
        super().test_structured_output_pydantic_2_v1(model)

    @property
    def has_tool_choice(self):
        # GLM 5.4 rejects forced tool calls ("required" or a named function) with
        # HTTP 400; only "auto" and "none" are supported. Tool calling itself works.
        return not _GLM

    @property
    def supports_image_inputs(self):
        # All Verda Inference models accept base64 image input (docs.verda.com).
        return True
