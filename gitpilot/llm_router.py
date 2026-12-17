"""Multi-provider LLM router and OpenAI-compatible ADK BaseLlm adapter."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.models.google_llm import Gemini
from google.genai import types
from pydantic import Field

from gitpilot.config import Settings

PROVIDER_ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse 'provider:model' or bare Gemini model name into (provider, model)."""
    cleaned = (spec or "").strip()
    if ":" in cleaned:
        prefix, rest = cleaned.split(":", 1)
        if prefix.lower() in {"gemini", "groq", "openai", "ollama"}:
            return prefix.lower(), rest.strip()
    return "gemini", cleaned or "gemini-3.5-flash-lite"


def is_hoppable_error(exc: BaseException) -> bool:
    """Return True when an error warrants hopping to the next model/provider."""
    text = str(exc).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "503",
        "overloaded",
        "temporarily unavailable",
        "not found",
        "404",
        "connecterror",
        "timeout",
    )
    return code in {429, 503} or any(m in text for m in markers)


def _schema_to_json(schema: Any) -> dict[str, Any]:
    if schema is None:
        return {"type": "object", "properties": {}}
    if hasattr(schema, "model_dump"):
        data = schema.model_dump(exclude_none=True)
    elif isinstance(schema, dict):
        data = dict(schema)
    else:
        return {"type": "object", "properties": {}}

    # Normalize Google GenAI uppercase types (STRING -> string) for OpenAI JSON Schema
    if "type" in data and isinstance(data["type"], str):
        data["type"] = data["type"].lower()
    if "properties" in data and isinstance(data["properties"], dict):
        data["properties"] = {k: _schema_to_json(v) for k, v in data["properties"].items()}
    if "items" in data:
        data["items"] = _schema_to_json(data["items"])
    return data


class OpenAICompatibleLlm(BaseLlm):
    """Lightweight ADK BaseLlm adapter for Groq, OpenAI, and local Ollama."""

    endpoint: str = Field(...)
    api_key: str = Field(default="", repr=False)

    def _to_openai_messages(self, llm_request: LlmRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        sys_inst = getattr(llm_request.config, "system_instruction", None) if llm_request.config else None
        if sys_inst:
            sys_text = sys_inst if isinstance(sys_inst, str) else "\n".join(
                getattr(p, "text", "") for p in getattr(sys_inst, "parts", []) if getattr(p, "text", None)
            )
            if sys_text.strip():
                messages.append({"role": "system", "content": sys_text.strip()})

        for content in llm_request.contents or []:
            role = "assistant" if content.role == "model" else "user"
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_responses: list[dict[str, Any]] = []

            for part in content.parts or []:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                elif getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append(
                        {
                            "id": fc.id or f"call_{fc.name}",
                            "type": "function",
                            "function": {
                                "name": fc.name,
                                "arguments": json.dumps(fc.args or {}),
                            },
                        }
                    )
                elif getattr(part, "function_response", None):
                    fr = part.function_response
                    tool_responses.append(
                        {
                            "role": "tool",
                            "tool_call_id": fr.id or f"call_{fr.name}",
                            "name": fr.name,
                            "content": json.dumps(fr.response if fr.response is not None else {}),
                        }
                    )

            if text_parts or tool_calls:
                msg: dict[str, Any] = {"role": role, "content": "\n".join(text_parts) if text_parts else None}
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                messages.append(msg)
            messages.extend(tool_responses)

        return messages

    def _to_openai_tools(self, llm_request: LlmRequest) -> list[dict[str, Any]]:
        tools_out: list[dict[str, Any]] = []
        cfg_tools = getattr(llm_request.config, "tools", None) if llm_request.config else None
        for tool in cfg_tools or []:
            for decl in getattr(tool, "function_declarations", None) or []:
                tools_out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": decl.name,
                            "description": decl.description or "",
                            "parameters": _schema_to_json(decl.parameters),
                        },
                    }
                )
        return tools_out

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(llm_request),
            "temperature": 0.2,
        }
        tools = self._to_openai_tools(llm_request)
        if tools:
            payload["tools"] = tools

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(self.endpoint, headers=headers, json=payload)

        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} from {self.model}: {resp.text[:300]}")

        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        parts: list[types.Part] = []

        if message.get("content"):
            parts.append(types.Part(text=message["content"]))
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        id=tc.get("id") or None,
                        name=fn.get("name", ""),
                        args=parsed_args,
                    )
                )
            )

        yield LlmResponse(
            content=types.Content(role="model", parts=parts or [types.Part(text="")]),
            partial=False,
            turn_complete=True,
        )


def build_adk_model(spec: str, settings: Settings) -> str | BaseLlm:
    """Resolve a model spec into a Gemini model string or OpenAICompatibleLlm."""
    provider, model_name = parse_model_spec(spec)
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY not configured for Gemini model.")
        return Gemini(model=model_name, client_kwargs={"api_key": settings.gemini_api_key})
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY not configured for Groq model.")
        return OpenAICompatibleLlm(
            model=model_name,
            endpoint=PROVIDER_ENDPOINTS["groq"],
            api_key=settings.groq_api_key,
        )
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY not configured for OpenAI model.")
        return OpenAICompatibleLlm(
            model=model_name,
            endpoint=PROVIDER_ENDPOINTS["openai"],
            api_key=settings.openai_api_key,
        )
    if provider == "ollama":
        base = settings.ollama_base_url.rstrip("/")
        return OpenAICompatibleLlm(
            model=model_name,
            endpoint=f"{base}/v1/chat/completions",
            api_key="ollama",
        )
    raise ValueError(f"Unsupported provider '{provider}' in '{spec}'.")
