"""LangChain's standard integration tests for ChatOpperAI.

They make many live calls. Run them with a real key:

    OPPER_API_KEY=... pytest tests/integration_tests/test_chat_models.py
"""

from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_opperai import DEFAULT_MODEL, ChatOpperAI


class TestChatOpperAIIntegration(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> type[ChatOpperAI]:
        return ChatOpperAI

    @property
    def chat_model_params(self) -> dict:
        return {"model": DEFAULT_MODEL}

    @property
    def has_tool_choice(self) -> bool:
        # Current Claude models refuse a forced tool choice.
        return False

    @property
    def structured_output_kwargs(self) -> dict:
        return {"method": "json_schema"}

    @property
    def supports_image_inputs(self) -> bool:
        return True
