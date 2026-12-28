"""Unit tests for ChatOpperAI and OpperProvider. No network."""

import json
import sys
from typing import Any

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_tests.unit_tests import ChatModelUnitTests
from pydantic import BaseModel

from langchain_opperai import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    ChatOpperAI,
    OpperProvider,
)

PARENT_SPAN = "span_035muUBQZZ24sagGvXYS2z"


class TestChatOpperAIUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[ChatOpperAI]:
        return ChatOpperAI

    @property
    def chat_model_params(self) -> dict:
        return {"api_key": "test", "model": DEFAULT_MODEL}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {"OPPER_API_KEY": "api_key"},
            {"model": DEFAULT_MODEL},
            {"openai_api_key": "api_key"},
        )


@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return "sunny"


class Joke(BaseModel):
    setup: str
    punchline: str


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPPER_API_KEY", "from-env")
    llm = ChatOpperAI()
    assert llm.model_name == DEFAULT_MODEL == "anthropic/claude-sonnet-5-5"
    assert llm.openai_api_base == DEFAULT_BASE_URL == "https://api.opper.ai/v3/compat"
    assert llm.openai_api_key is not None
    assert llm.openai_api_key.get_secret_value() == "from-env"  # type: ignore[union-attr]
    assert llm.stream_usage is True
    assert llm._llm_type == "opper"
    assert llm._get_ls_params()["ls_provider"] == "opper"


def test_missing_key_never_falls_back_to_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPPER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    with pytest.raises(ValueError, match="OPPER_API_KEY"):
        ChatOpperAI()
    with pytest.raises(ValueError, match="OPPER_API_KEY"):
        OpperProvider()


def test_old_constructor_arguments_still_work() -> None:
    with pytest.warns(DeprecationWarning, match="opper_client"):
        llm = ChatOpperAI(
            api_key="test",
            task_name="chat",
            model_name="openai/gpt-5-mini",
            instructions="Be brief.",
            parent_span_id=PARENT_SPAN,
            opper_client=object(),  # type: ignore[call-arg]
        )
    assert llm.model_name == "openai/gpt-5-mini"
    assert llm.model_kwargs == {}
    payload = llm._get_request_payload("hi")
    assert "opper_client" not in payload


def test_default_payload_sends_nothing_current_claude_refuses() -> None:
    llm = ChatOpperAI(api_key="test")
    payload = llm._get_request_payload([HumanMessage("hi")])
    assert payload == {
        "model": DEFAULT_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": "hi"}],
    }

    bound = llm.bind_tools([get_weather])
    tool_payload = llm._get_request_payload([HumanMessage("hi")], **bound.kwargs)  # type: ignore[attr-defined]
    assert "tool_choice" not in tool_payload
    assert "temperature" not in tool_payload
    assert [t["function"]["name"] for t in tool_payload["tools"]] == ["get_weather"]


def test_structured_output_uses_json_schema_not_a_forced_tool() -> None:
    llm = ChatOpperAI(api_key="test")
    structured = llm.with_structured_output(Joke)
    bound = structured.first  # type: ignore[attr-defined]
    assert "tool_choice" not in bound.kwargs
    assert bound.kwargs["response_format"] is Joke


def test_instructions_merge_into_the_system_message() -> None:
    llm = ChatOpperAI(api_key="test", instructions="Be brief.")

    payload = llm._get_request_payload([HumanMessage("hi")])
    assert payload["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]

    payload = llm._get_request_payload(
        [SystemMessage("Speak French."), HumanMessage("hi")]
    )
    assert payload["messages"] == [
        {"role": "system", "content": "Be brief.\n\nSpeak French."},
        {"role": "user", "content": "hi"},
    ]


def test_opper_headers() -> None:
    llm = ChatOpperAI(api_key="test")
    assert "extra_headers" not in llm._get_request_payload("hi")

    llm = ChatOpperAI(api_key="test", task_name="summarize", parent_span_id=PARENT_SPAN)
    assert llm._get_request_payload("hi")["extra_headers"] == {
        "X-Opper-Name": "summarize",
        "X-Opper-Parent-Span-Id": PARENT_SPAN,
    }

    # Headers given for one call win.
    payload = llm._get_request_payload("hi", extra_headers={"X-Opper-Name": "other"})
    assert payload["extra_headers"]["X-Opper-Name"] == "other"


def test_provider_models_follow_the_current_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, dict]] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        calls.append((method, url, kwargs["json"]))
        assert kwargs["headers"] == {"Authorization": "Bearer test"}
        request = httpx.Request(method, url)
        if method == "POST":
            body = {"data": {"id": PARENT_SPAN, "trace_id": "trace_1", "name": "t"}}
            return httpx.Response(200, json=body, request=request)
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx, "request", fake_request)

    provider = OpperProvider(api_key="test")
    llm = provider.create_chat_model(task_name="step", instructions="Be brief.")
    assert llm.openai_api_key.get_secret_value() == "test"  # type: ignore[union-attr]
    assert (
        "X-Opper-Parent-Span-Id" not in llm._get_request_payload("hi")["extra_headers"]
    )

    assert provider.start_trace("workflow", "input") == PARENT_SPAN
    headers = llm._get_request_payload("hi")["extra_headers"]
    assert headers == {"X-Opper-Name": "step", "X-Opper-Parent-Span-Id": PARENT_SPAN}

    provider.end_trace("output")
    assert provider.current_trace_id is None
    assert (
        "X-Opper-Parent-Span-Id" not in llm._get_request_payload("hi")["extra_headers"]
    )

    (m1, url1, body1), (m2, url2, body2) = calls
    assert (m1, url1) == ("POST", "https://api.opper.ai/v3/spans")
    assert body1["name"] == "workflow" and body1["input"] == "input"
    assert "start_time" in body1
    assert (m2, url2) == ("PATCH", f"https://api.opper.ai/v3/spans/{PARENT_SPAN}")
    assert body2["output"] == "output" and "end_time" in body2


def test_provider_structured_model() -> None:
    provider = OpperProvider(api_key="test")
    structured = provider.create_structured_model(
        task_name="joke", instructions="Be funny.", output_schema=Joke
    )
    bound = structured.first  # type: ignore[attr-defined]
    assert bound.bound.instructions == "Be funny."
    assert bound.kwargs["response_format"] is Joke


def test_add_metric_explains_it_is_gone() -> None:
    with pytest.raises(NotImplementedError, match="retired"):
        OpperProvider(api_key="test").add_metric("span", "accuracy", 1.0)


def test_span_api_needs_a_compat_base_url() -> None:
    provider = OpperProvider(api_key="test", base_url="https://example.com/v1")
    with pytest.raises(ValueError, match="/compat"):
        provider.start_trace("t")


def _mock_http_client(handler: Any) -> Any:
    """An HTTP client for the openai SDK whose requests go to `handler`."""
    # The openai SDK builds on httpx or on its fork httpx2, depending on its
    # version: take MockTransport from the one it uses.
    http_lib = sys.modules[
        openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0]
    ]
    return openai.DefaultHttpxClient(transport=http_lib.MockTransport(handler))


def test_request_reaches_opper_with_key_headers_and_body() -> None:
    seen: dict[str, Any] = {}

    def handler(request: Any) -> Any:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        http_lib = sys.modules[type(request).__module__.split(".")[0]]
        return http_lib.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Paris."},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7,
                },
            },
        )

    llm = ChatOpperAI(
        api_key="test-key",
        task_name="capital",
        parent_span_id=PARENT_SPAN,
        http_client=_mock_http_client(handler),
        max_retries=0,
    )
    message = llm.invoke("What is the capital of France?")

    assert message.content == "Paris."
    assert seen["url"] == "https://api.opper.ai/v3/compat/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer test-key"
    assert seen["headers"]["x-opper-name"] == "capital"
    assert seen["headers"]["x-opper-parent-span-id"] == PARENT_SPAN
    assert seen["body"] == {
        "model": DEFAULT_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
    }
