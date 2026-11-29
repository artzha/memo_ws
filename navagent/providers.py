"""Stateless, provider-native conversations carrying the same local MCP exchange."""

from copy import deepcopy
from dataclasses import dataclass
import json


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict

    def __post_init__(self):
        if (not isinstance(self.id, str) or not self.id or self.name not in ("observe", "step")
                or not isinstance(self.arguments, dict)):
            raise ValueError("Malformed or unknown navigation tool call")


def one_call(items, kind):
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("Provider returned invalid output items")
    calls = [item for item in items if item.get("type") == kind]
    if len(calls) != 1:
        raise ValueError("Expected exactly one navigation tool call")
    return calls[0]


def content_blocks(parts, provider):
    """Convert MCP content to the native image and text types used by each API."""
    blocks = []
    for part in parts:
        if part.type == "text":
            blocks.append({"type": "input_text" if provider == "openai" else "text", "text": part.text})
        elif part.type != "image":
            raise ValueError("Unsupported navigation observation content")
        elif provider == "openai":
            blocks.append({"type": "input_image", "detail": "auto",
                           "image_url": f"data:{part.mimeType};base64,{part.data}"})
        elif provider == "anthropic":
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": part.mimeType,
                                                       "data": part.data}})
        else:
            blocks.append({"type": "image", "mime_type": part.mimeType, "data": part.data})
    return blocks


def function_declaration(tool):
    return {"type": "function", "name": tool.name, "description": tool.description,
            "parameters": tool.inputSchema}


class GeminiInteractions:
    url = "https://generativelanguage.googleapis.com/v1/interactions"

    def __init__(self, model, instruction, tools, observation):
        self.history = [{"type": "user_input", "content": content_blocks(observation, "gemini")}]
        self.body = {"model": model, "system_instruction": instruction, "input": self.history,
                     "tools": [function_declaration(tool) for tool in tools],
                     "store": False, "generation_config": {"tool_choice": "validated"}}
        if model == "gemini-4-hydrogen":
            # Preserve the original deployed Hydrogen latency setting. Other
            # models need not support a thinking-level parameter.
            self.body["generation_config"]["thinking_level"] = "low"

    @staticmethod
    def headers(key):
        return {"x-goog-api-key": key}

    def receive(self, body):
        if body.get("status") not in ("requires_action", "completed"):
            raise ValueError("Gemini interaction did not complete a tool call")
        steps = body.get("steps")
        call = one_call(steps, "function_call")
        self.history.extend(steps)  # Include signed thought steps verbatim.
        return ToolCall(call.get("id"), call.get("name"), call.get("arguments"))

    def tool_result(self, call, parts):
        self.history.append({"type": "function_result", "name": call.name, "call_id": call.id,
                             "result": content_blocks(parts, "gemini")})


class OpenAIResponses:
    url = "https://api.openai.com/v1/responses"

    def __init__(self, model, instruction, tools, observation):
        self.history = [{"role": "user", "content": content_blocks(observation, "openai")}]
        self.body = {"model": model, "instructions": instruction, "input": self.history, "store": False,
                     "include": ["reasoning.encrypted_content"], "parallel_tool_calls": False,
                     "tool_choice": "required",
                     "tools": [{**function_declaration(tool), "strict": True} for tool in tools]}

    @staticmethod
    def headers(key):
        return {"Authorization": f"Bearer {key}"}

    def receive(self, body):
        if body.get("status") != "completed":
            raise ValueError("OpenAI response did not complete a tool call")
        output = body.get("output")
        call = one_call(output, "function_call")
        # Stateless Responses continuations replay all items, including encrypted reasoning.
        self.history.extend(output)
        arguments = call.get("arguments")
        if not isinstance(arguments, str):
            raise ValueError("OpenAI function arguments must be a JSON string")
        return ToolCall(call.get("call_id"), call.get("name"), json.loads(arguments))

    def tool_result(self, call, parts):
        self.history.append({"type": "function_call_output", "call_id": call.id,
                             "output": content_blocks(parts, "openai")})


def anthropic_input_schema(tool):
    if tool.name != "step":
        return tool.inputSchema

    # Claude's strict decoder accepts nested numeric arrays but not exact lengths.
    # Only relax the outbound declaration. MCP still validates the original schema.
    schema = deepcopy(tool.inputSchema)
    actions = schema["properties"]["actions"]
    for axis in (actions, actions["items"]):
        del axis["minItems"], axis["maxItems"]
    return schema


class AnthropicMessages:
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model, instruction, tools, observation):
        self.history = [{"role": "user", "content": content_blocks(observation, "anthropic")}]
        self.body = {"model": model, "system": instruction, "messages": self.history, "max_tokens": 4096,
                     "tools": [{"name": tool.name, "description": tool.description,
                                "strict": True, "input_schema": anthropic_input_schema(tool)} for tool in tools],
                     # Current Claude models support auto with parallel calls disabled.
                     "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}

    @staticmethod
    def headers(key):
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}

    def receive(self, body):
        if body.get("stop_reason") != "tool_use":
            raise ValueError("Anthropic message did not complete a tool call")
        content = body.get("content")
        call = one_call(content, "tool_use")
        self.history.append({"role": "assistant", "content": content})
        return ToolCall(call.get("id"), call.get("name"), call.get("input"))

    def tool_result(self, call, parts):
        self.history.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id,
                                                          "content": content_blocks(parts, "anthropic")}]})


CONVERSATIONS = {"gemini": GeminiInteractions, "openai": OpenAIResponses, "anthropic": AnthropicMessages}
