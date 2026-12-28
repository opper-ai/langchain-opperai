# langchain-opperai

LangChain chat model for [Opper](https://opper.ai), the European AI gateway.

`ChatOpperAI` is LangChain's `ChatOpenAI` pointed at Opper's OpenAI-compatible API (`https://api.opper.ai/v3/compat`) with your Opper API key. Everything `ChatOpenAI` does works with it: `invoke`, `stream`, async, tool calling, structured output, token usage and callbacks, with any model Opper serves.

> **Upgrading from 0.0.1?** Version 0.0.1 used Opper's Call API, which was retired on 2026-11-01, so every call it makes fails. Version 0.1.0 uses Opper's OpenAI-compatible API instead. See [Upgrading from 0.0.1](#upgrading-from-001) for what changed.

## Installation

```bash
pip install -U langchain-opperai
```

## Setup

Create an API key at [platform.opper.ai](https://platform.opper.ai) and set it as an environment variable:

```bash
export OPPER_API_KEY="your-opper-api-key"
```

## Quick start

```python
from langchain_opperai import ChatOpperAI

llm = ChatOpperAI()  # anthropic/claude-sonnet-5-5 by default

message = llm.invoke("What is the capital of France?")
print(message.content)  # The capital of France is Paris.
```

Pick another model with `model`. Every id from [the model list](https://api.opper.ai/v3/models) works, for example `vertexai/claude-sonnet-5-5-eu` to keep the call in the EU:

```python
llm = ChatOpperAI(model="vertexai/claude-sonnet-5-5-eu")
```

## Streaming

```python
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

The last chunk carries the token usage (`usage_metadata`).

## Tool calling

```python
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"It is sunny in {city}."


llm_with_tools = ChatOpperAI().bind_tools([get_weather])
message = llm_with_tools.invoke("What is the weather in Paris right now?")
print(message.tool_calls)
# [{'name': 'get_weather', 'args': {'city': 'Paris'}, 'id': '...', 'type': 'tool_call'}]
```

## Structured output

```python
from pydantic import BaseModel, Field


class CityFacts(BaseModel):
    city: str = Field(description="Name of the city")
    country: str = Field(description="Country the city is in")


structured_llm = ChatOpperAI().with_structured_output(CityFacts)
facts = structured_llm.invoke("Tell me about Lyon.")
print(facts)  # city='Lyon' country='France'
```

`with_structured_output` uses a JSON schema response format by default (`method="json_schema"`).

## Instructions and call names

`instructions` is a system prompt added before the messages of every call. `task_name` names the call in Opper's traces (it is sent as the `X-Opper-Name` header).

```python
llm = ChatOpperAI(
    task_name="translate",
    instructions="Translate the user's text to French. Answer with the translation only.",
)
print(llm.invoke("I love programming.").content)
```

## Tracing with OpperProvider

`OpperProvider` creates models that share one API key and one trace. Between `start_trace` and `end_trace`, every call those models make is nested under the trace's root span in [Opper's trace view](https://platform.opper.ai).

```python
from pydantic import BaseModel
from langchain_opperai import OpperProvider


class Answer(BaseModel):
    answer: str
    confidence: float


provider = OpperProvider()
chat_model = provider.create_chat_model(
    task_name="chat",
    instructions="You are a helpful assistant.",
)
structured_model = provider.create_structured_model(
    task_name="structured_chat",
    instructions="Answer the question and rate your confidence from 0 to 1.",
    output_schema=Answer,
)

provider.start_trace("conversation", "User asks about Python")
explanation = chat_model.invoke("What is Python?")
rated = structured_model.invoke("Is Python older than Java?")  # an Answer
provider.end_trace(rated.answer)
```

To nest calls under a span of your own without a provider, pass its id as `parent_span_id`.

Traces are only stored when your project has a retention period. See [Opper retention](https://docs.opper.ai/control-plane/rules/retention).

## LangGraph

```python
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from langchain_opperai import ChatOpperAI

llm = ChatOpperAI(
    task_name="langgraph_chat", instructions="You are a helpful assistant."
)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def chat_node(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


workflow = StateGraph(State)
workflow.add_node("chat", chat_node)
workflow.set_entry_point("chat")
workflow.add_edge("chat", END)
app = workflow.compile()

result = app.invoke({"messages": [HumanMessage(content="Hello!")]})
print(result["messages"][-1].content)
```

## Cost and routing details

Set `include_response_headers=True` to get Opper's response headers in `response_metadata["headers"]`, such as `x-opper-cost` (the call's cost in USD) and `x-opper-served-model`.

## Notes on current Claude models

Current Claude models, such as the default `anthropic/claude-sonnet-5-5`, refuse:

- a `temperature`,
- a forced tool choice: `bind_tools(..., tool_choice="any")`, `"required"` or a tool name, and `with_structured_output(..., method="function_calling")`,
- a conversation that ends with an assistant message (a prefilled answer).

`ChatOpperAI` sends none of these unless you set them.

## API reference

### ChatOpperAI

Takes every `ChatOpenAI` argument (`max_tokens`, `reasoning_effort`, `timeout`, `max_retries`, `model_kwargs`, `extra_body` and so on), plus:

| Argument | Default | What it does |
| --- | --- | --- |
| `model` (or `model_name`) | `anthropic/claude-sonnet-5-5` | Opper model id |
| `api_key` | `OPPER_API_KEY` | Opper API key. Never falls back to `OPENAI_API_KEY` |
| `base_url` | `https://api.opper.ai/v3/compat` | Opper's OpenAI-compatible API |
| `instructions` | none | System prompt added before the messages of every call |
| `task_name` | none | Name of the call in traces (`X-Opper-Name`) |
| `parent_span_id` | none | Span to nest each call under (`X-Opper-Parent-Span-Id`) |
| `stream_usage` | `True` | Token usage at the end of a stream |

### OpperProvider

| Method | What it does |
| --- | --- |
| `OpperProvider(api_key=None, base_url=..., timeout=30.0)` | Reads `OPPER_API_KEY` when `api_key` is not given |
| `create_chat_model(task_name=None, model_name=..., instructions=None, **kwargs)` | A `ChatOpperAI` that joins the provider's current trace |
| `create_structured_model(task_name, instructions, output_schema, model_name=..., **kwargs)` | Same, with `with_structured_output(output_schema)`: `invoke` returns an `output_schema` instance |
| `start_trace(name, input_data=None)` | Creates the trace's root span and returns its id |
| `end_trace(output_data=None)` | Records the root span's end time and output |
| `add_metric(...)` | Raises `NotImplementedError`: Opper's current API has no span metrics endpoint |

## Upgrading from 0.0.1

| 0.0.1 | 0.1.0 |
| --- | --- |
| Called the Call API (`/v2/call`) through the `opperai` SDK, retired on 2026-11-01 | Calls `https://api.opper.ai/v3/compat` through `langchain-openai` |
| Default model `anthropic/claude-3.5-sonnet` (no longer offered) | Default model `anthropic/claude-sonnet-5-5` |
| `instructions` defaulted to a generic prompt | No system prompt unless you set `instructions` |
| `task_name` defaulted to `"chat"` | No call name unless you set `task_name` |
| `opper_client=` | Ignored with a deprecation warning. Use `api_key` |
| `with_structured_output` returned an `AIMessage` with the object in `additional_kwargs["parsed"]` | Returns the object itself, as in every LangChain chat model |
| `additional_kwargs` of messages were sent as structured input | Not sent. Put the input in the message content, for example as JSON |
| `additional_kwargs["span_id"]` on each answer | Removed. Use `include_response_headers=True`, or the trace view |
| `OpperProvider.client` (an `opperai` client) | Removed |
| `OpperProvider.add_metric` | Raises `NotImplementedError` |
| Python 3.9 and `langchain-core` 0.3 | Python 3.11 or newer, `langchain-core` and `langchain-openai` 1.x |

Knowledge bases (indexes) were shut down on 2026-11-15. This package never wrapped them, and has nothing to change for them.

## Development

```bash
poetry install --with test,lint,typing
make test             # unit tests, no network
make lint             # ruff and mypy
OPPER_API_KEY=... poetry run pytest tests/integration_tests/test_smoke.py -v   # 4 live calls
```

`tests/integration_tests/test_chat_models.py` runs LangChain's standard integration tests, which make many live calls.

## License

MIT

## Links

- [Opper](https://opper.ai) and [docs.opper.ai](https://docs.opper.ai)
- [Opper's Chat Completions API](https://docs.opper.ai/v3-api-reference/compatibility/chat-completions)
- [LangChain](https://python.langchain.com) and [LangGraph](https://langchain-ai.github.io/langgraph/)
