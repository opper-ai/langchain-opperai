"""A few live calls against Opper with the default model.

Run with a real key (each test makes one model call):

    OPPER_API_KEY=... pytest tests/integration_tests/test_smoke.py -v
"""

import logging
import os

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from langchain_opperai import DEFAULT_MODEL, ChatOpperAI, OpperProvider

log = logging.getLogger(__name__)

pytestmark = pytest.mark.skipif(
    not os.getenv("OPPER_API_KEY"), reason="OPPER_API_KEY is not set"
)


@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"It is sunny in {city}."


class CityFacts(BaseModel):
    city: str = Field(description="Name of the city")
    country: str = Field(description="Country the city is in")


def test_invoke_in_trace() -> None:
    provider = OpperProvider()
    root_span_id = provider.start_trace("langchain-opperai smoke test", "invoke")
    llm = provider.create_chat_model(
        task_name="smoke-invoke", instructions="Answer in one short sentence."
    )
    message = llm.invoke("What is the capital of France?")
    provider.end_trace(message.content)
    log.info("invoke: %r, usage %s", message.content, message.usage_metadata)

    assert llm.model_name == DEFAULT_MODEL
    assert "Paris" in str(message.content)
    assert message.response_metadata["model_name"] == DEFAULT_MODEL
    assert message.usage_metadata and message.usage_metadata["output_tokens"] > 0

    # The call's span is nested under the trace's root span.
    root = httpx.get(
        f"https://api.opper.ai/v3/spans/{root_span_id}",
        headers={"Authorization": f"Bearer {os.environ['OPPER_API_KEY']}"},
    ).json()["data"]
    trace = httpx.get(
        f"https://api.opper.ai/v3/traces/{root['trace_id']}",
        headers={"Authorization": f"Bearer {os.environ['OPPER_API_KEY']}"},
    ).json()["data"]
    children = [s for s in trace["spans"] if s.get("parent_id") == root_span_id]
    log.info(
        "trace %s: %s",
        root["trace_id"],
        [(s["name"], s.get("type")) for s in trace["spans"]],
    )
    assert [s["name"] for s in children] == ["smoke-invoke"]


def test_stream() -> None:
    llm = ChatOpperAI()
    chunks = list(llm.stream("Count from 1 to 5, separated by commas."))
    text = "".join(str(c.content) for c in chunks)
    full = chunks[0]
    for chunk in chunks[1:]:
        full = full + chunk

    log.info(
        "stream: %d chunks, text %r, usage %s", len(chunks), text, full.usage_metadata
    )
    assert len([c for c in chunks if c.content]) > 1
    assert "1" in text and "5" in text
    assert isinstance(full, AIMessageChunk)
    assert full.usage_metadata and full.usage_metadata["output_tokens"] > 0


def test_tool_binding() -> None:
    llm = ChatOpperAI().bind_tools([get_weather])
    message = llm.invoke("What is the weather in Paris right now?")

    log.info("tool calls: %s", message.tool_calls)
    assert message.tool_calls, message
    call = message.tool_calls[0]
    assert call["name"] == "get_weather"
    assert "paris" in call["args"]["city"].lower()


def test_structured_output() -> None:
    llm = ChatOpperAI().with_structured_output(CityFacts)
    facts = llm.invoke("Tell me about Lyon.")

    log.info("structured: %r", facts)
    assert isinstance(facts, CityFacts)
    assert facts.city.lower() == "lyon"
    assert facts.country.lower() == "france"
