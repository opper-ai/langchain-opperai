# Changelog

## 0.1.0 (unreleased)

Version 0.0.1 called Opper's Call API (`/v2/call`) through the `opperai` SDK. Opper retired that API on 2026-11-01, so every call made with 0.0.1 fails with a 404. This release moves the package to Opper's OpenAI-compatible API.

### Changed

- `ChatOpperAI` is now a subclass of LangChain's `ChatOpenAI` that calls `https://api.opper.ai/v3/compat` with your Opper API key (`api_key` or `OPPER_API_KEY`). Streaming, native async, tool calling, structured output and token usage all work as in `ChatOpenAI`.
- The default model is `anthropic/claude-sonnet-5-5`. The old default, `anthropic/claude-3.5-sonnet`, is no longer offered.
- `instructions` is sent as a system message (merged into the first system message when there is one). It no longer has a default value.
- `task_name` is sent as the `X-Opper-Name` header and no longer defaults to `"chat"`.
- `parent_span_id`, and the current trace of an `OpperProvider`, are sent as the `X-Opper-Parent-Span-Id` header.
- `with_structured_output` returns the parsed object, as in every LangChain chat model, and uses a JSON schema response format by default. It accepts Pydantic classes, TypedDicts and JSON schemas.
- `OpperProvider.start_trace` and `end_trace` use Opper's `/v3/spans` API.
- `OpperProvider.create_chat_model` and `create_structured_model` pass extra keyword arguments to `ChatOpperAI`.
- The API key is never taken from `OPENAI_API_KEY`: without `api_key` or `OPPER_API_KEY`, `ChatOpperAI` and `OpperProvider` raise a `ValueError`.
- Requires Python 3.11 or newer, `langchain-core` 1.x and `langchain-openai` 1.x. The `opperai` dependency is gone.

### Deprecated

- `opper_client` is ignored with a warning. Pass `api_key` instead.

### Removed

- Message `additional_kwargs` are no longer sent to the model as structured input. Put the input in the message content.
- Answers no longer carry `span_id`, `structured` or the raw JSON payload in `additional_kwargs`. Set `include_response_headers=True` for Opper's response headers (cost, served model).
- `OpperProvider.client`.
- `OpperProvider.add_metric` raises `NotImplementedError`: Opper's current API has no span metrics endpoint.
- The `tests/demo.py` script and the `docs/provider.ipynb` notebook, which showed Call API features that no longer exist. `docs/chat.ipynb` is rewritten for this release.

## 0.0.1 (2025-08-28)

First release, on Opper's Call API.
