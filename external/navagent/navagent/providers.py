"""Stateless, provider-native multimodal conversations for local MCP tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import json
from typing import Any


VALID_TOOL_NAMES: frozenset[str] = frozenset(("observe", "step"))


@dataclass
class ToolCall:
    """Validated navigation tool invocation returned by a provider."""

    id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or not self.id
            or self.name not in VALID_TOOL_NAMES
            or not isinstance(self.arguments, dict)
        ):
            raise ValueError("Malformed or unknown navigation tool call")


def one_call(items: Any, kind: str) -> dict[str, Any]:
    """Ensure the provider emitted exactly one tool call of type ``kind``."""
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("Provider returned invalid output items")
    calls = [item for item in items if item.get("type") == kind]
    if len(calls) != 1:
        raise ValueError("Expected exactly one navigation tool call")
    return calls[0]


def content_blocks(parts: Sequence[Any], provider: str) -> list[dict[str, Any]]:
    """Convert MCP content parts into provider-native text and image blocks."""
    blocks: list[dict[str, Any]] = []
    for part in parts:
        if part.type == "text":
            blocks.append(
                {
                    "type": "input_text" if provider == "openai" else "text",
                    "text": part.text,
                }
            )
        elif part.type != "image":
            raise ValueError("Unsupported navigation observation content")
        elif provider == "openai":
            blocks.append(
                {
                    "type": "input_image",
                    "detail": "auto",
                    "image_url": f"data:{part.mimeType};base64,{part.data}",
                }
            )
        elif provider == "anthropic":
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": part.mimeType,
                        "data": part.data,
                    },
                }
            )
        else:
            blocks.append(
                {
                    "type": "image",
                    "mime_type": part.mimeType,
                    "data": part.data,
                }
            )
    return blocks


def function_declaration(tool: Any) -> dict[str, Any]:
    """Build a function-tool declaration shared by Gemini and OpenAI."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.inputSchema,
    }


def anthropic_input_schema(tool: Any) -> dict[str, Any]:
    """Relax array length bounds for Anthropic's strict tool decoder.

    Claude's strict decoder accepts nested numeric arrays but rejects ``minItems``
    / ``maxItems``. The local MCP server still enforces the exact 16x4 shape.
    """
    if tool.name != "step":
        return tool.inputSchema

    schema = deepcopy(tool.inputSchema)
    actions = schema["properties"]["actions"]
    for axis in (actions, actions["items"]):
        del axis["minItems"], axis["maxItems"]
    return schema


def _collect_text_fragments(value: Any) -> list[str]:
    """Extract non-empty text strings from nested provider summary structures."""
    fragments: list[str] = []
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            fragments.append(cleaned)
    elif isinstance(value, list):
        for entry in value:
            fragments.extend(_collect_text_fragments(entry))
    elif isinstance(value, dict):
        for key in ("text", "thinking", "thought", "summary"):
            if key in value:
                fragments.extend(_collect_text_fragments(value[key]))
    return fragments


def _first_nonneg_int(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed >= 0:
            return parsed
    return 0


class ProviderConversation(ABC):
    """Common interface for stateless multi-turn provider tool conversations."""

    url: str
    history: list[dict[str, Any]]
    body: dict[str, Any]

    @staticmethod
    @abstractmethod
    def headers(key: str) -> dict[str, str]:
        """HTTP authentication headers for a single request."""

    @abstractmethod
    def receive(self, body: dict[str, Any]) -> ToolCall:
        """Validate a provider response, append assistant turn to history, and return its tool call."""

    @abstractmethod
    def tool_result(self, call: ToolCall, parts: Sequence[Any]) -> None:
        """Append the local MCP tool result to the conversation history."""

    @abstractmethod
    def trace_metadata(self) -> dict[str, Any]:
        """Return provider-specific request configuration for trajectory logging."""

    @abstractmethod
    def extract_thinking(self, body: dict[str, Any]) -> list[str]:
        """Extract human-readable reasoning or thinking text from a provider response."""

    @abstractmethod
    def extract_usage(self, body: dict[str, Any]) -> dict[str, int] | None:
        """Extract normalized token usage counters from a provider response, or ``None`` if absent."""


class GeminiInteractions(ProviderConversation):
    """Google Gemini Interactions API conversation."""

    url = "https://generativelanguage.googleapis.com/v1/interactions"

    def __init__(
        self,
        model: str,
        instruction: str,
        tools: Sequence[Any],
        observation: Sequence[Any],
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.history = [{"type": "user_input", "content": content_blocks(observation, "gemini")}]
        self.body: dict[str, Any] = {
            "model": model,
            "system_instruction": instruction,
            "input": self.history,
            "tools": [function_declaration(tool) for tool in tools],
            "store": False,
            "generation_config": {"tool_choice": "validated"},
        }
        if reasoning_effort is not None:
            self.body["generation_config"]["thinking_level"] = reasoning_effort
        elif model == "gemini-4-hydrogen":
            # Preserve the deployed Hydrogen latency setting. Other models may not
            # accept a thinking_level parameter.
            self.body["generation_config"]["thinking_level"] = "low"

    @staticmethod
    def headers(key: str) -> dict[str, str]:
        return {"x-goog-api-key": key}

    def receive(self, body: dict[str, Any]) -> ToolCall:
        if body.get("status") not in ("requires_action", "completed"):
            raise ValueError("Gemini interaction did not complete a tool call")
        steps = body.get("steps")
        call = one_call(steps, "function_call")
        self.history.extend(steps)  # Preserve signed thought steps verbatim.
        return ToolCall(call.get("id"), call.get("name"), call.get("arguments"))

    def tool_result(self, call: ToolCall, parts: Sequence[Any]) -> None:
        self.history.append(
            {
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": content_blocks(parts, "gemini"),
            }
        )

    def trace_metadata(self) -> dict[str, Any]:
        return {"generation_config": deepcopy(self.body.get("generation_config"))}

    def extract_thinking(self, body: dict[str, Any]) -> list[str]:
        steps = body.get("steps")
        if not isinstance(steps, list):
            return []
        thoughts: list[str] = []
        for item in steps:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "thought":
                thoughts.extend(_collect_text_fragments(item))
            elif item_type == "model_output":
                thoughts.extend(_collect_text_fragments(item.get("content")))
        return thoughts

    def extract_usage(self, body: dict[str, Any]) -> dict[str, int] | None:
        usage = body.get("usage")
        if not isinstance(usage, dict):
            usage = body.get("usageMetadata") or body.get("usage_metadata")
        if not isinstance(usage, dict):
            return None
        input_tokens = _first_nonneg_int(
            usage,
            "total_input_tokens",
            "totalInputTokens",
            "prompt_token_count",
            "promptTokenCount",
            "input_tokens",
        )
        cached_tokens = _first_nonneg_int(
            usage,
            "total_cached_tokens",
            "totalCachedTokens",
            "cached_content_token_count",
            "cachedContentTokenCount",
            "cached_tokens",
        )
        reasoning_tokens = _first_nonneg_int(
            usage,
            "total_thought_tokens",
            "totalThoughtTokens",
            "thoughts_token_count",
            "thoughtsTokenCount",
            "reasoning_tokens",
        )
        raw_output = _first_nonneg_int(
            usage,
            "total_output_tokens",
            "totalOutputTokens",
            "candidates_token_count",
            "candidatesTokenCount",
            "output_tokens",
        )
        tool_use_tokens = _first_nonneg_int(usage, "total_tool_use_tokens", "totalToolUseTokens")
        raw_total = _first_nonneg_int(
            usage,
            "total_tokens",
            "totalTokens",
            "total_token_count",
            "totalTokenCount",
        )
        # Gemini bills thought tokens at the output rate. Add them when reported separately from output.
        if reasoning_tokens > 0 and (
            raw_total == 0
            or raw_total >= input_tokens + raw_output + reasoning_tokens
            or raw_output < reasoning_tokens
        ):
            output_tokens = raw_output + reasoning_tokens
        else:
            output_tokens = raw_output
        total_tokens = raw_total if raw_total > 0 else input_tokens + output_tokens + tool_use_tokens
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": 0,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }


class OpenAIResponses(ProviderConversation):
    """OpenAI Responses API conversation."""

    url = "https://api.openai.com/v1/responses"

    def __init__(
        self,
        model: str,
        instruction: str,
        tools: Sequence[Any],
        observation: Sequence[Any],
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.history = [{"role": "user", "content": content_blocks(observation, "openai")}]
        self.body: dict[str, Any] = {
            "model": model,
            "instructions": instruction,
            "input": self.history,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "parallel_tool_calls": False,
            "tool_choice": "required",
            "tools": [{**function_declaration(tool), "strict": True} for tool in tools],
        }
        if reasoning_effort is not None:
            self.body["reasoning"] = {"effort": reasoning_effort}

    @staticmethod
    def headers(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    def receive(self, body: dict[str, Any]) -> ToolCall:
        if body.get("status") != "completed":
            raise ValueError("OpenAI response did not complete a tool call")
        output = body.get("output")
        call = one_call(output, "function_call")
        # Stateless continuations replay every output item, including encrypted reasoning.
        self.history.extend(output)
        arguments = call.get("arguments")
        if not isinstance(arguments, str):
            raise ValueError("OpenAI function arguments must be a JSON string")
        return ToolCall(call.get("call_id"), call.get("name"), json.loads(arguments))

    def tool_result(self, call: ToolCall, parts: Sequence[Any]) -> None:
        self.history.append(
            {
                "type": "function_call_output",
                "call_id": call.id,
                "output": content_blocks(parts, "openai"),
            }
        )

    def trace_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "include": deepcopy(self.body.get("include")),
            "parallel_tool_calls": self.body.get("parallel_tool_calls"),
            "tool_choice": self.body.get("tool_choice"),
        }
        if "reasoning" in self.body:
            meta["reasoning"] = deepcopy(self.body["reasoning"])
        return meta

    def extract_thinking(self, body: dict[str, Any]) -> list[str]:
        output = body.get("output")
        if not isinstance(output, list):
            return []
        thoughts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "reasoning":
                thoughts.extend(_collect_text_fragments(item.get("summary")))
            elif item_type == "message":
                thoughts.extend(_collect_text_fragments(item.get("content")))
        return thoughts

    def extract_usage(self, body: dict[str, Any]) -> dict[str, int] | None:
        usage = body.get("usage")
        if not isinstance(usage, dict):
            return None
        input_tokens = _first_nonneg_int(usage, "input_tokens", "prompt_tokens")
        output_tokens = _first_nonneg_int(usage, "output_tokens", "completion_tokens")
        in_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details")
        out_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details")
        cached_tokens = (
            _first_nonneg_int(in_details, "cached_tokens") if isinstance(in_details, dict) else 0
        )
        cache_write_tokens = (
            _first_nonneg_int(in_details, "cache_write_tokens") if isinstance(in_details, dict) else 0
        )
        reasoning_tokens = (
            _first_nonneg_int(out_details, "reasoning_tokens") if isinstance(out_details, dict) else 0
        )
        total_tokens = _first_nonneg_int(usage, "total_tokens") or (input_tokens + output_tokens)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }


class AnthropicMessages(ProviderConversation):
    """Anthropic Messages API conversation."""

    url = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        model: str,
        instruction: str,
        tools: Sequence[Any],
        observation: Sequence[Any],
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.history = [{"role": "user", "content": content_blocks(observation, "anthropic")}]
        self.body: dict[str, Any] = {
            "model": model,
            "system": instruction,
            "messages": self.history,
            "max_tokens": 4096,
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "strict": True,
                    "input_schema": anthropic_input_schema(tool),
                }
                for tool in tools
            ],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        if reasoning_effort is not None:
            self.body["thinking"] = {"type": "adaptive"}
            self.body["output_config"] = {"effort": reasoning_effort}

    @staticmethod
    def headers(key: str) -> dict[str, str]:
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}

    def receive(self, body: dict[str, Any]) -> ToolCall:
        if body.get("stop_reason") != "tool_use":
            raise ValueError("Anthropic message did not complete a tool call")
        content = body.get("content")
        call = one_call(content, "tool_use")
        self.history.append({"role": "assistant", "content": content})
        return ToolCall(call.get("id"), call.get("name"), call.get("input"))

    def tool_result(self, call: ToolCall, parts: Sequence[Any]) -> None:
        self.history.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": content_blocks(parts, "anthropic"),
                    }
                ],
            }
        )

    def trace_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "max_tokens": self.body.get("max_tokens"),
            "tool_choice": deepcopy(self.body.get("tool_choice")),
        }
        if "thinking" in self.body:
            meta["thinking"] = deepcopy(self.body["thinking"])
        if "output_config" in self.body:
            meta["output_config"] = deepcopy(self.body["output_config"])
        return meta

    def extract_thinking(self, body: dict[str, Any]) -> list[str]:
        content = body.get("content")
        if not isinstance(content, list):
            return []
        thoughts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "thinking":
                thoughts.extend(_collect_text_fragments(item.get("thinking")))
            elif item_type == "text":
                thoughts.extend(_collect_text_fragments(item.get("text")))
        return thoughts

    def extract_usage(self, body: dict[str, Any]) -> dict[str, int] | None:
        usage = body.get("usage")
        if not isinstance(usage, dict):
            return None
        uncached_input = _first_nonneg_int(usage, "input_tokens")
        cached_tokens = _first_nonneg_int(usage, "cache_read_input_tokens")
        cache_write_tokens = _first_nonneg_int(usage, "cache_creation_input_tokens")
        input_tokens = uncached_input + cached_tokens + cache_write_tokens
        output_tokens = _first_nonneg_int(usage, "output_tokens")
        reasoning_tokens = _first_nonneg_int(usage, "thinking_tokens", "reasoning_tokens")
        total_tokens = input_tokens + output_tokens
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }


CONVERSATIONS: dict[str, type[ProviderConversation]] = {
    "gemini": GeminiInteractions,
    "openai": OpenAIResponses,
    "anthropic": AnthropicMessages,
}
