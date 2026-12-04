from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_verda import ChatVerda


class TestVerdaStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self):
        return ChatVerda

    @property
    def chat_model_params(self):
        return {"model": "kimi-k3-1-pro", "api_key": "unit-test"}

    @property
    def init_from_env_params(self):
        return (
            {"VERDA_INFERENCE_API_KEY": "env-key"},
            {"model": "kimi-k3-1-pro"},
            {"openai_api_key": "env-key", "openai_api_base": "https://inference.verda.com/v1"},
        )
