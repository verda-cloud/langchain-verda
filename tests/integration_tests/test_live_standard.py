import os

import pytest
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_verda import ChatVerda


@pytest.mark.skipif(os.getenv("VERDA_LIVE_TESTS") != "1", reason="live tests disabled")
class TestVerdaLiveStandard(ChatModelIntegrationTests):
    @property
    def chat_model_class(self):
        return ChatVerda

    @property
    def chat_model_params(self):
        return {"model": os.environ.get("VERDA_TEST_MODEL", "kimi-k3-1-pro")}
