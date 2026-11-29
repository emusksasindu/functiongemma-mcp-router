"""Convert MCP / OpenAI tool JSON into shapes Hugging Face apply_chat_template accepts."""

from __future__ import annotations

import json
from typing import Any


def _openai_function(tool: dict[str, Any]) -> dict[str, Any]:
    if "function" in tool and isinstance(tool["function"], dict):
        fn = tool["function"]
        return {
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            },
        }
    if "name" in tool and "inputSchema" in tool:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["inputSchema"]
                or {"type": "object", "properties": {}},
            },
        }
    if "name" in tool and "parameters" in tool:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["parameters"],
            },
        }
    raise ValueError(
        "Each tool must be OpenAI function format, or MCP {name, description, inputSchema}"
    )


def parse_tools_json(tools_json: str | None) -> list[dict[str, Any]]:
    if not tools_json or not tools_json.strip():
        return []
    data = json.loads(tools_json)
    if not isinstance(data, list):
        raise ValueError("tools_json must be a JSON array")
    return [_openai_function(t) for t in data]


def mcp_tool_list_to_openai(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert catalog MCP tool dicts (name, description, inputSchema) to OpenAI tools."""
    return [_openai_function(t) for t in mcp_tools]


def tools_for_hf_template(openai_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """HF accepts OpenAI-style tool dicts on apply_chat_template(tools=...)."""
    return openai_tools
