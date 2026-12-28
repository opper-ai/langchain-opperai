"""Opper chat model for LangChain, built on Opper's OpenAI-compatible API."""

from __future__ import annotations

import os
import warnings
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core._api import LangChainDeprecationWarning
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import LangSmithParams
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.utils import secret_from_env
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"
"""Model used when none is given. See https://api.opper.ai/v3/models for others."""

DEFAULT_BASE_URL = "https://api.opper.ai/v3/compat"
"""Opper's OpenAI-compatible API."""

_API_KEY_ENV = "OPPER_API_KEY"
_NAME_HEADER = "X-Opper-Name"
_PARENT_SPAN_HEADER = "X-Opper-Parent-Span-Id"

# Constructor arguments of 0.0.x that only the retired Call API used. They are
# accepted and ignored with a warning, so that code written for 0.0.x keeps
# running instead of sending them to the model as request fields.
_RETIRED_ARGS = {
    "opper_client": (
        "`opper_client` is ignored: langchain-opperai no longer uses the `opperai` "
        "SDK. Pass `api_key` (or set OPPER_API_KEY) instead."
    ),
}


def _missing_api_key_error() -> ValueError:
    return ValueError(
        "An Opper API key is required: pass `api_key` or set the OPPER_API_KEY "
        "environment variable. Create a key at https://platform.opper.ai."
    )


class ChatOpperAI(ChatOpenAI):
    """Chat model that calls Opper through its OpenAI-compatible API.

    `ChatOpperAI` is LangChain's `ChatOpenAI` pointed at
    `https://api.opper.ai/v3/compat` with your Opper API key, so every
    `ChatOpenAI` feature works: `invoke`, `stream`, async, `bind_tools`,
    `with_structured_output`, usage metadata and callbacks.

    Setup:
        Install `langchain-opperai` and set the environment variable
        `OPPER_API_KEY`.

        .. code-block:: bash

            pip install -U langchain-opperai
            export OPPER_API_KEY="your-api-key"

    Key init args:
        model: Opper model id, for example `anthropic/claude-sonnet-5-5`
            (the default). Old name `model_name` also works.
        instructions: Optional system prompt, added before the messages of
            every call.
        task_name: Optional name for the call. Opper names the call's span
            (and the trace, when the span is its root) after it.
        parent_span_id: Optional Opper span id to nest the call's span under.
        api_key: Opper API key. Defaults to the `OPPER_API_KEY` environment
            variable.
        base_url: Defaults to `https://api.opper.ai/v3/compat`.

    Instantiate:
        .. code-block:: python

            from langchain_opperai import ChatOpperAI

            llm = ChatOpperAI(
                model="anthropic/claude-sonnet-5-5",
                instructions="You are a helpful AI assistant.",
            )

    Invoke:
        .. code-block:: python

            llm.invoke("What is the capital of France?")

    Structured output:
        .. code-block:: python

            from pydantic import BaseModel

            class Joke(BaseModel):
                setup: str
                punchline: str

            llm.with_structured_output(Joke).invoke("Tell me a joke about cats")

    Current Claude models refuse a `temperature`, a forced tool choice
    (`tool_choice="any"`, `"required"` or a tool name, which also covers
    `with_structured_output(method="function_calling")`) and a conversation
    that ends with an assistant message. None of these is sent unless you set
    it.
    """

    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)

    model_name: str = Field(default=DEFAULT_MODEL, alias="model")
    """Opper model id. Defaults to `anthropic/claude-sonnet-5-5`."""

    openai_api_key: (
        SecretStr | Callable[[], str] | Callable[[], Awaitable[str]] | None
    ) = Field(
        alias="api_key", default_factory=secret_from_env(_API_KEY_ENV, default=None)
    )
    """Opper API key. Defaults to the `OPPER_API_KEY` environment variable."""

    openai_api_base: str | None = Field(default=DEFAULT_BASE_URL, alias="base_url")
    """Base URL of Opper's OpenAI-compatible API."""

    stream_usage: bool | None = True
    """Report token usage at the end of a stream. Opper supports it."""

    task_name: str | None = None
    """Name of the call, sent as the `X-Opper-Name` header."""

    instructions: str | None = None
    """System prompt added before the messages of every call."""

    parent_span_id: str | None = None
    """Opper span to nest each call under, sent as `X-Opper-Parent-Span-Id`."""

    provider_ref: OpperProvider | None = Field(default=None, exclude=True)
    """Provider whose current trace each call joins (set by `OpperProvider`)."""

    @model_validator(mode="before")
    @classmethod
    def _opper_before(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        for name, message in _RETIRED_ARGS.items():
            if name in values:
                values.pop(name)
                warnings.warn(message, LangChainDeprecationWarning, stacklevel=2)
        # Never fall back to OPENAI_API_KEY: that key would be sent to Opper.
        if (
            values.get("api_key") is None
            and values.get("openai_api_key") is None
            and not os.getenv(_API_KEY_ENV)
        ):
            raise _missing_api_key_error()
        return values

    @property
    def _llm_type(self) -> str:
        return "opper"

    @classmethod
    def is_lc_serializable(cls) -> bool:
        # LangChain's loader only revives classes on its own allowlist, so a
        # serialized ChatOpperAI could not be loaded again. As in 0.0.x, it is
        # not serializable.
        return False

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "opper"
        return params

    def _current_parent_span_id(self) -> str | None:
        if self.provider_ref is not None and self.provider_ref.current_trace_id:
            return self.provider_ref.current_trace_id
        return self.parent_span_id

    def _opper_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.task_name:
            headers[_NAME_HEADER] = self.task_name
        parent = self._current_parent_span_id()
        if parent:
            headers[_PARENT_SPAN_HEADER] = parent
        return headers

    def _with_instructions(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if not self.instructions:
            return messages
        first = messages[0] if messages else None
        if isinstance(first, SystemMessage) and isinstance(first.content, str):
            # Merge into one system message: some models take only one.
            merged = SystemMessage(content=f"{self.instructions}\n\n{first.content}")
            return [merged, *messages[1:]]
        return [SystemMessage(content=self.instructions), *messages]

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        messages = self._with_instructions(self._convert_input(input_).to_messages())
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        headers = self._opper_headers()
        if headers:
            extra = payload.get("extra_headers")
            # Headers passed for one call win over the model's own.
            payload["extra_headers"] = {
                **headers,
                **(dict(extra) if isinstance(extra, Mapping) else {}),
            }
        return payload


class OpperProvider:
    """Creates `ChatOpperAI` models that share an Opper API key and a trace.

    Setup:
        .. code-block:: bash

            pip install -U langchain-opperai
            export OPPER_API_KEY="your-api-key"

    Instantiate:
        .. code-block:: python

            from langchain_opperai import OpperProvider

            provider = OpperProvider()
            llm = provider.create_chat_model(
                task_name="chat",
                instructions="You are a helpful AI assistant.",
            )

    Tracing:
        Every model the provider creates joins the provider's current trace.

        .. code-block:: python

            provider.start_trace("conversation", "User wants help with X")
            llm.invoke("Help me with X")
            provider.end_trace("Provided help")
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
    ) -> None:
        """Initialize the provider.

        Args:
            api_key: Opper API key. Defaults to the `OPPER_API_KEY` environment
                variable.
            base_url: Base URL of Opper's OpenAI-compatible API. The span
                endpoints are found next to it.
            timeout: Timeout in seconds for the span requests of
                `start_trace` and `end_trace`.
        """
        resolved_key = api_key or os.getenv(_API_KEY_ENV)
        if not resolved_key:
            raise _missing_api_key_error()
        self.api_key: str = resolved_key
        self.base_url = base_url
        self.timeout = timeout
        self.current_trace_id: str | None = None

    def create_chat_model(
        self,
        task_name: str | None = None,
        model_name: str = DEFAULT_MODEL,
        instructions: str | None = None,
        **kwargs: Any,
    ) -> ChatOpperAI:
        """Create a chat model that joins this provider's current trace.

        Args:
            task_name: Name of the call in Opper's traces.
            model_name: Opper model id.
            instructions: System prompt added before the messages of every call.
            **kwargs: Any other `ChatOpperAI` (and `ChatOpenAI`) argument, such
                as `max_tokens` or `reasoning_effort`.
        """
        return ChatOpperAI(
            api_key=SecretStr(self.api_key),
            base_url=self.base_url,
            model=model_name,
            task_name=task_name,
            instructions=instructions,
            provider_ref=self,
            **kwargs,
        )

    def create_structured_model(
        self,
        task_name: str | None,
        instructions: str | None,
        output_schema: type[BaseModel],
        model_name: str = DEFAULT_MODEL,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Create a model that answers with an instance of `output_schema`.

        Same as `create_chat_model(...).with_structured_output(output_schema)`.
        `invoke` returns an `output_schema` instance.
        """
        model = self.create_chat_model(
            task_name=task_name,
            model_name=model_name,
            instructions=instructions,
            **kwargs,
        )
        return model.with_structured_output(output_schema)

    def start_trace(self, name: str, input_data: Any = None) -> str:
        """Start a trace that the provider's models join until `end_trace`.

        Creates a root span named `name` in Opper and returns its id. The
        spans of the calls made by the provider's models nest under it.
        """
        body: dict[str, Any] = {"name": name, "start_time": _now()}
        if input_data is not None:
            body["input"] = str(input_data)
        response = self._request("POST", "/spans", body)
        span_id = response["data"]["id"]
        self.current_trace_id = span_id
        return span_id

    def end_trace(self, output_data: Any = None) -> None:
        """End the current trace: record its end time and output."""
        if not self.current_trace_id:
            return
        body: dict[str, Any] = {"end_time": _now()}
        if output_data is not None:
            body["output"] = str(output_data)
        self._request("PATCH", f"/spans/{self.current_trace_id}", body)
        self.current_trace_id = None

    def add_metric(
        self, span_id: str, dimension: str, value: float, comment: str = ""
    ) -> None:
        """Not available: Opper's current API has no endpoint for span metrics."""
        raise NotImplementedError(
            "add_metric is no longer available: it used the Opper API that was "
            "retired on 2026-11-01, and the current API has no span metrics "
            "endpoint. Record the value in your own system, or in the trace's "
            "output with end_trace."
        )

    def _request(self, method: str, path: str, body: dict[str, Any]) -> Any:
        url = _api_url(self.base_url) + path
        response = httpx.request(
            method,
            url,
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        if response.is_error:
            raise RuntimeError(
                f"Opper {method} {path} failed with HTTP {response.status_code}: "
                f"{response.text}"
            )
        return response.json() if response.content else None


def _api_url(base_url: str) -> str:
    """Return the v3 API root for an OpenAI-compatible base URL."""
    root = base_url.rstrip("/")
    if not root.endswith("/compat"):
        raise ValueError(
            f"Cannot find Opper's span API from base_url {base_url!r}: "
            "expected a URL ending in /compat, such as "
            f"{DEFAULT_BASE_URL}."
        )
    return root[: -len("/compat")]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


ChatOpperAI.model_rebuild()
