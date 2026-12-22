"""Только текстовые вызовы команды. Настройки обычных чатов не расширяются."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from urllib.parse import urlsplit

import httpx

from agent.llm import LLMClient, LLMError, LLMResponse
from agent.llm_errors import classify_http_error
from agent.model_config import ResolvedModel
from agent.usage import valid_token_count
from agent.wire import WireRequest

NATIVE = {"openai_responses", "anthropic"}
MAX_BYTES = 1024 * 1024


def compatible(model: ResolvedModel) -> bool:
    url = urlsplit(model.base_url)
    return bool(
        model.kind in NATIVE
        and model.api_key
        and model.auth is None
        and model.dialect == "chat"
        and not model.headers
        and url.scheme == "https"
        and url.hostname
        and not url.username
        and not url.password
        and not url.query
        and not url.fragment
    )


def _invalid() -> LLMError:
    return LLMError("Провайдер не вернул завершённый текстовый ответ.")


def _read(kind: str, body: Any) -> LLMResponse:
    if not isinstance(body, dict) or body.get("error"):
        raise _invalid()
    if kind == "anthropic":
        if (
            body.get("type") != "message"
            or body.get("role") != "assistant"
            or body.get("stop_reason") != "end_turn"
        ):
            raise _invalid()
        blocks = body.get("content")
        expected = "text"
    else:
        if body.get("status") != "completed" or body.get("incomplete_details"):
            raise _invalid()
        output = body.get("output")
        if not isinstance(output, list) or any(not isinstance(x, dict) for x in output):
            raise _invalid()
        items = [x for x in output if x.get("type") != "reasoning"]
        if len(items) != 1:
            raise _invalid()
        item = items[0]
        if (
            item.get("type") != "message"
            or item.get("role") != "assistant"
            or item.get("status") != "completed"
        ):
            raise _invalid()
        blocks = item.get("content")
        expected = "output_text"
    if not isinstance(blocks, list) or not blocks:
        raise _invalid()
    parts: list[str] = []
    for block in blocks:
        if (
            not isinstance(block, dict)
            or block.get("type") != expected
            or not isinstance(block.get("text"), str)
        ):
            raise _invalid()
        parts.append(block["text"])
    usage = body.get("usage") or {}
    if not isinstance(usage, dict):
        raise _invalid()
    return LLMResponse(
        "".join(parts),
        [],
        "stop",
        valid_token_count(usage.get("input_tokens")),
        valid_token_count(usage.get("output_tokens")),
    )


async def native_text(client: LLMClient, request: WireRequest) -> LLMResponse:
    model = client.model
    if not compatible(model) or request.payload.get("tools"):
        raise _invalid()
    system, user = request.payload["messages"]
    if system["role"] != "system" or user["role"] != "user":
        raise _invalid()
    limit = request.payload["max_tokens"]
    headers, verify = await client.transport_settings()
    payload: dict[str, Any] = {"model": model.model, "stream": False}
    if model.kind == "anthropic":
        path = "/messages"
        headers.pop("Authorization", None)
        headers.update({"x-api-key": model.api_key, "anthropic-version": "2023-06-01"})
        payload.update(system=system["content"], messages=[user], max_tokens=limit)
    else:
        path = "/responses"
        payload.update(
            instructions=system["content"],
            input=user["content"],
            max_output_tokens=limit,
            store=False,
        )
    async with asyncio.timeout(min(model.inference_timeout_seconds, model.timeout_seconds)):
        async with httpx.AsyncClient(
            timeout=model.timeout_seconds, verify=verify, trust_env=False, follow_redirects=False
        ) as http:
            async with http.stream(
                "POST", model.base_url.rstrip("/") + path, json=payload, headers=headers
            ) as response:
                raw = bytearray()
                async for chunk in response.aiter_bytes(65536):
                    if len(raw) + len(chunk) > MAX_BYTES:
                        raise _invalid()
                    raw.extend(chunk)
                if response.status_code != 200:
                    info = classify_http_error(response.status_code, raw.decode(errors="replace"))
                    raise LLMError("Ошибка API модели.", info=info) from httpx.HTTPStatusError(
                        "API", request=response.request, response=response
                    )
    try:
        return _read(model.kind, json.loads(raw))
    except (ValueError, RecursionError):
        raise _invalid() from None
