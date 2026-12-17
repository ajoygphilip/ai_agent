from __future__ import annotations

import asyncio
import json
import random
import uuid
from typing import Any

import httpx

from app.ai.exceptions import (
    InvalidLLMProviderException,
    InvalidRequest,
    LLMException,
    LLMTimeout,
    ProviderUnavailable,
    RateLimited,
)
from app.observability import span

from ....models import (
    ChatRole,
    GenerationConfig,
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    Usage,
)

# Groq exposes an OpenAI-compatible API
BASE_URL = "https://api.groq.com/openai/v1"
MAX_ATTEMPTS = 4
MAX_RETRY_AFTER = 30.0

# Groq signals errors via HTTP status (see console.groq.com/docs/errors)
RETRYABLE = {429, 498, 500, 502, 503}
GROQ_ERROR_MAP = {
    400: InvalidRequest,
    401: InvalidLLMProviderException,
    403: InvalidLLMProviderException,
    404: InvalidLLMProviderException,
    413: InvalidRequest,
    422: InvalidRequest,
    429: RateLimited,
    498: ProviderUnavailable,  # flex tier at capacity
    500: ProviderUnavailable,
    502: ProviderUnavailable,
    503: ProviderUnavailable,
}

# OpenAI-style finish reasons -> the stop reasons the Bedrock adapter emits
FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
}


class GroqClient:
    provider = "groq"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._config = GenerationConfig(temperature=0.5, max_tokens=300)

    @classmethod
    def from_settings(cls, settings) -> GroqClient:
        client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={
                "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(120.0, connect=5.0),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=50),
        )
        return cls(client)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _to_provider_messages(messages: list[Message]) -> list[dict]:
        # Chat Completions has no separate system field: system stays inline.
        items: list[dict] = []

        for msg in messages:
            if msg.role == ChatRole.SYSTEM:
                items.append({"role": "system", "content": msg.content})
            elif msg.role == ChatRole.TOOL:
                # one "tool" message per result (Bedrock packs them into one user turn)
                for r in msg.tool_results:
                    items.append(
                        {
                            "role": "tool",
                            "tool_call_id": r.tool_call_id,
                            # no status field in this API, so flag errors in-band
                            "content": f"Error: {r.output}" if r.is_error else r.output,
                        }
                    )
            else:
                item: dict[str, Any] = {
                    "role": msg.role.value,
                    "content": msg.content or None,
                }
                if msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                # arguments is a JSON *string* here, not an object
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                elif not msg.content:
                    continue  # nothing to send
                items.append(item)

        return items

    @staticmethod
    def _to_provider_config(config: GenerationConfig) -> dict:
        mapping = {
            "temperature": config.temperature,
            "max_completion_tokens": config.max_tokens,
        }
        return {k: v for k, v in mapping.items() if v is not None}

    def _to_provider_tools(self, request: LLMRequest) -> list[dict] | None:
        if not request.tools:
            return None

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]

    def _to_chat_response(self, raw_response: dict, model: str) -> LLMResponse:
        choices = raw_response.get("choices") or []
        if not choices:
            raise LLMException("Groq returned no choices")

        choice = choices[0]
        message = choice.get("message") or {}

        text = message.get("content") or ""
        tool_calls: list[ToolCall] = []

        for tc in message.get("tool_calls") or []:
            fn = tc["function"]
            raw_args = fn.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError as e:
                raise LLMException(
                    f"Model produced invalid JSON arguments for tool {fn.get('name')!r}: {raw_args!r}"
                ) from e
            tool_calls.append(
                ToolCall(
                    tool_call_id=tc.get("id") or str(uuid.uuid4()),
                    name=fn["name"],
                    arguments=arguments,
                )
            )

        usage = None
        raw = raw_response.get("usage")
        if raw:
            usage = Usage(
                input_tokens=raw.get("prompt_tokens", 0),
                output_tokens=raw.get("completion_tokens", 0),
            )

        finish = choice.get("finish_reason")
        return LLMResponse(
            text=text,
            model=model,
            provider=self.provider,
            usage=usage,
            finish_reason=FINISH_REASON_MAP.get(finish, finish),
            tool_calls=tool_calls,
        )

    @staticmethod
    def _parse_error(resp: httpx.Response) -> str:
        try:
            err = resp.json().get("error", {})
            return f"{err.get('type', 'error')}: {err.get('message', resp.text)}"
        except (ValueError, AttributeError):
            return resp.text

    @staticmethod
    def _backoff(resp: httpx.Response, attempt: int) -> float:
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return min(float(retry_after), MAX_RETRY_AFTER)
            except ValueError:
                pass
        # exponential backoff with jitter
        return min(2**attempt, 10) * (0.5 + random.random() / 2)

    async def _post(self, payload: dict) -> dict:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await self._client.post("/chat/completions", json=payload)
            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
                raise LLMTimeout(str(e)) from e
            except httpx.ConnectError as e:
                raise ProviderUnavailable(str(e)) from e
            except httpx.HTTPError as e:
                raise LLMException(str(e)) from e

            if resp.is_success:
                return resp.json()

            if resp.status_code in RETRYABLE and attempt < MAX_ATTEMPTS:
                await asyncio.sleep(self._backoff(resp, attempt))
                continue

            exception_class = GROQ_ERROR_MAP.get(resp.status_code, LLMException)
            raise exception_class(f"{resp.status_code} {self._parse_error(resp)}")

        raise LLMException("retry loop exhausted")  # unreachable

    async def generate(self, request: LLMRequest) -> LLMResponse:
        async with span(
            "llm.generate", n_messages=len(request.messages), model=request.model
        ) as rec:
            messages = self._to_provider_messages(request.messages)
            tools = self._to_provider_tools(request)

            payload: dict[str, Any] = {"model": request.model, "messages": messages}
            if tools:
                payload["tools"] = tools
            payload.update(self._to_provider_config(request.config or self._config))

            response = await self._post(payload)

            ret = self._to_chat_response(response, request.model)
            rec.set(**(ret.usage.model_dump() if ret.usage else {}))
            return ret