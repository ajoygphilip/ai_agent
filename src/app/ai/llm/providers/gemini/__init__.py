from __future__ import annotations

import asyncio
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

BASE_URL = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"
MAX_ATTEMPTS = 4

# Gemini error.status values (google.rpc.Code names)
RETRYABLE = {
    "INTERNAL",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
}
GEMINI_ERROR_MAP = {
    "UNAUTHENTICATED": InvalidLLMProviderException,
    "PERMISSION_DENIED": InvalidLLMProviderException,
    "NOT_FOUND": InvalidLLMProviderException,
    "INVALID_ARGUMENT": InvalidRequest,
    "FAILED_PRECONDITION": InvalidRequest,
    "OUT_OF_RANGE": InvalidRequest,
    "RESOURCE_EXHAUSTED": RateLimited,
    "DEADLINE_EXCEEDED": LLMTimeout,
    "INTERNAL": ProviderUnavailable,
    "UNAVAILABLE": ProviderUnavailable,
}
# Fallback when the body has no parsable error.status
HTTP_STATUS_MAP = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}

# Gemini -> the stop reasons the Bedrock adapter emits, so callers stay provider-agnostic
FINISH_REASON_MAP = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
}

# Gemini 3 requires `thoughtSignature` to be echoed back on function-call parts,
# and our ToolCall model has no slot for it, so it rides along inside tool_call_id.
_SIG_SEP = "::sig::"


def _pack_id(call_id: str, signature: str | None) -> str:
    return f"{call_id}{_SIG_SEP}{signature}" if signature else call_id


def _unpack_id(packed: str) -> tuple[str, str | None]:
    call_id, _, signature = packed.partition(_SIG_SEP)
    return call_id, (signature or None)


class GeminiClient:
    provider = "gemini"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._config = GenerationConfig(temperature=0.5, max_tokens=300)

    @classmethod
    def from_settings(cls, settings) -> GeminiClient:
        client = httpx.AsyncClient(
            base_url=f"{BASE_URL}/{API_VERSION}",
            headers={
                "x-goog-api-key": settings.GEMINI_API_KEY,
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(120.0, connect=5.0),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=50),
        )
        return cls(client)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _to_provider_messages(
        messages: list[Message],
    ) -> tuple[dict | None, list[dict]]:
        system_parts: list[dict] = []
        items: list[dict] = []
        # Gemini's functionResponse needs the function *name*; our tool results
        # only carry the call id, so remember id -> name from earlier tool calls.
        call_names: dict[str, str] = {}

        for msg in messages:
            if msg.role == ChatRole.SYSTEM:
                system_parts.append({"text": msg.content})
            elif msg.role == ChatRole.TOOL:
                parts: list[dict] = []
                for r in msg.tool_results:
                    real_id, _ = _unpack_id(r.tool_call_id)
                    parts.append(
                        {
                            "functionResponse": {
                                "id": real_id,
                                "name": call_names.get(r.tool_call_id, "unknown_tool"),
                                # response must be a JSON object
                                "response": {"error": r.output}
                                if r.is_error
                                else {"output": r.output},
                            }
                        }
                    )
                items.append({"role": "user", "parts": parts})
            else:
                parts = []
                if msg.content:  # Gemini rejects empty text parts
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    call_names[tc.tool_call_id] = tc.name
                    real_id, signature = _unpack_id(tc.tool_call_id)
                    part: dict[str, Any] = {
                        "functionCall": {
                            "id": real_id,
                            "name": tc.name,
                            "args": tc.arguments,
                        }
                    }
                    if signature:
                        part["thoughtSignature"] = signature
                    parts.append(part)
                if not parts:
                    continue
                role = "model" if msg.role == ChatRole.ASSISTANT else "user"
                items.append({"role": role, "parts": parts})

        system = {"parts": system_parts} if system_parts else None
        return system, items

    @staticmethod
    def _to_provider_config(config: GenerationConfig) -> dict:
        mapping = {
            "temperature": config.temperature,
            "maxOutputTokens": config.max_tokens,
        }
        return {k: v for k, v in mapping.items() if v is not None}

    def _to_provider_tools(self, request: LLMRequest) -> list[dict] | None:
        if not request.tools:
            return None

        return [
            {
                "functionDeclarations": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        # accepts full JSON Schema (the `parameters` field is an OpenAPI subset)
                        "parametersJsonSchema": tool.input_schema,
                    }
                    for tool in request.tools
                ]
            }
        ]

    def _to_chat_response(self, raw_response: dict, model: str) -> LLMResponse:
        candidates = raw_response.get("candidates") or []
        if not candidates:
            reason = (raw_response.get("promptFeedback") or {}).get("blockReason")
            raise InvalidRequest(f"Gemini returned no candidates (blockReason={reason})")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []

        text = ""
        tool_calls: list[ToolCall] = []

        for part in parts:
            if part.get("thought"):  # thought summaries, not user-facing output
                continue
            if "text" in part:
                text += part["text"]
            elif "functionCall" in part:
                fc = part["functionCall"]
                call_id = fc.get("id") or str(uuid.uuid4())
                tool_calls.append(
                    ToolCall(
                        tool_call_id=_pack_id(call_id, part.get("thoughtSignature")),
                        name=fc["name"],
                        arguments=fc.get("args", {}),
                    )
                )

        usage = None
        raw = raw_response.get("usageMetadata")
        if raw:
            usage = Usage(
                input_tokens=raw.get("promptTokenCount", 0),
                # thinking tokens are billed as output
                output_tokens=raw.get("candidatesTokenCount", 0)
                + raw.get("thoughtsTokenCount", 0),
            )

        finish = candidate.get("finishReason")
        if finish == "STOP" and tool_calls:
            finish_reason = "tool_use"
        else:
            finish_reason = FINISH_REASON_MAP.get(finish, finish.lower() if finish else None)

        return LLMResponse(
            text=text,
            model=model,
            provider=self.provider,
            usage=usage,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
        )

    @staticmethod
    def _parse_error(resp: httpx.Response) -> tuple[str, str]:
        try:
            err = resp.json().get("error", {})
        except ValueError:
            err = {}
        status = err.get("status") or HTTP_STATUS_MAP.get(resp.status_code, "")
        return status, err.get("message") or resp.text

    async def _post(self, model: str, payload: dict) -> dict:
        path = f"/models/{model.removeprefix('models/')}:generateContent"

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await self._client.post(path, json=payload)
            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
                raise LLMTimeout(str(e)) from e
            except httpx.ConnectError as e:
                raise ProviderUnavailable(str(e)) from e
            except httpx.HTTPError as e:
                raise LLMException(str(e)) from e

            if resp.is_success:
                return resp.json()

            status, message = self._parse_error(resp)
            if status in RETRYABLE and attempt < MAX_ATTEMPTS:
                # exponential backoff with jitter
                await asyncio.sleep(min(2**attempt, 10) * (0.5 + random.random() / 2))
                continue

            exception_class = GEMINI_ERROR_MAP.get(status, LLMException)
            raise exception_class(f"{resp.status_code} {status}: {message}")

        raise LLMException("retry loop exhausted")  # unreachable

    async def generate(self, request: LLMRequest) -> LLMResponse:
        print(LLMRequest.model_dump
        async with span(
            "llm.generate", n_messages=len(request.messages), model=request.model
        ) as rec:
            system, contents = self._to_provider_messages(request.messages)
            tools = self._to_provider_tools(request)

            payload: dict[str, Any] = {"contents": contents}
            if system:
                payload["systemInstruction"] = system
            if tools:
                payload["tools"] = tools

            generation_config = self._to_provider_config(request.config or self._config)
            if generation_config:
                payload["generationConfig"] = generation_config

            response = await self._post(request.model, payload)

            ret = self._to_chat_response(response, request.model)
            rec.set(**(ret.usage.model_dump() if ret.usage else {}))
            return ret