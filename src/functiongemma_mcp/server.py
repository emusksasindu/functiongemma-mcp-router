"""FunctionGemma MCP server for Cursor and other MCP hosts."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from functiongemma_mcp.catalog import (
    get_catalog_store,
    parse_functions_payload,
)
from functiongemma_mcp.engine import get_engine
from functiongemma_mcp.guide import GUIDE_VERSION, get_guide
from functiongemma_mcp.routing import list_functions_response, run_route
from functiongemma_mcp.tools_schema import parse_tools_json

mcp = FastMCP(
    "functiongemma",
    instructions=(
        "FunctionGemma MCP: local tool router with a persistent function catalog. "
        "Agents MUST call functiongemma_get_guide(topic=catalog) on first use. "
        "To see what can run: functiongemma_list_functions. "
        "To route user intent: functiongemma_route (uses catalog) or functiongemma_route_for_cursor. "
        "Execute returned functions[] via CallDynamicTool on each mcp_namespace — this server does not execute them."
    ),
)


async def _in_thread(fn, *args, **kwargs):
    return await asyncio.to_thread(fn, *args, **kwargs)


@mcp.resource("functiongemma://catalog")
def function_catalog_resource() -> str:
    """Full function catalog JSON for agents that read MCP resources."""
    store = get_catalog_store()
    return json.dumps(store.load().model_dump(mode="json"), indent=2)


@mcp.tool()
async def functiongemma_get_guide(topic: str | None = None) -> str:
    """
    Agent skill: how to use FunctionGemma MCP with Cursor (read this before routing).

    topic: overview, cursor, catalog, tools, security, troubleshooting, or full.
    """
    body = get_guide(topic)
    return json.dumps(
        {
            "guide_version": GUIDE_VERSION,
            "topic": topic or "full",
            "markdown": body,
        },
        indent=2,
    )


@mcp.tool()
async def functiongemma_list_functions(
    namespace: str | None = None,
    enabled_only: bool = True,
    tags_json: str | None = None,
    format: Literal["full", "mcp", "openai"] = "full",
) -> str:
    """
    Return the array of registered functions Cursor may perform (catalog output).

    Use format=mcp for {name, description, inputSchema, mcp_namespace} objects,
    format=openai for FunctionGemma/HF tool definitions, format=full for all fields.
    Call this when Cursor needs the functional list before routing or execution.
    """
    return await _in_thread(
        list_functions_response,
        namespace=namespace,
        enabled_only=enabled_only,
        tags_json=tags_json,
        format=format,
    )


@mcp.tool()
async def functiongemma_register_functions(
    functions_json: str,
    mode: Literal["merge", "replace"] = "merge",
) -> str:
    """
    Register or update functions in the persistent catalog.

    functions_json: JSON array (or {functions: [...]}) of:
      {name, description, inputSchema, mcp_namespace?, enabled?, tags?}
    mode: merge (default) upserts by name; replace clears then adds.
    """
    functions = parse_functions_payload(functions_json)
    store = get_catalog_store()
    cat = await _in_thread(store.register, functions, mode)
    return json.dumps(
        {
            "registered": len(functions),
            "total": len(cat.functions),
            "mode": mode,
            "updated_at": cat.updated_at,
        },
        indent=2,
    )


@mcp.tool()
async def functiongemma_unregister_functions(names_json: str) -> str:
    """Remove functions from the catalog by name. names_json: JSON array of strings."""
    names = json.loads(names_json)
    if not isinstance(names, list):
        raise ValueError("names_json must be a JSON array of function names")
    store = get_catalog_store()
    cat = await _in_thread(store.unregister, [str(n) for n in names])
    return json.dumps(
        {"removed": names, "total": len(cat.functions), "updated_at": cat.updated_at},
        indent=2,
    )


@mcp.tool()
async def functiongemma_get_function(name: str) -> str:
    """Return one registered function by name, or an error payload if missing."""
    store = get_catalog_store()
    fn = await _in_thread(store.get, name)
    if fn is None:
        return json.dumps({"error": "not_found", "name": name}, indent=2)
    return json.dumps(fn.model_dump(mode="json"), indent=2)


@mcp.tool()
async def functiongemma_route(
    user_message: str,
    tools_json: str | None = None,
    function_names_json: str | None = None,
    namespace: str | None = None,
    use_catalog: bool = True,
) -> str:
    """
    Route user_message to zero or more functions (primary routing API).

    Uses the registered catalog when use_catalog=true (default). Optional tools_json
    overrides/extends schemas for this call only. function_names_json limits catalog entries.
    Returns {action, functions[], tool_calls[], raw_text} with mcp_namespace on each function.
    """
    function_names: list[str] | None = None
    if function_names_json:
        function_names = json.loads(function_names_json)
        if not isinstance(function_names, list):
            raise ValueError("function_names_json must be a JSON array")

    payload = await _in_thread(
        run_route,
        user_message,
        tools_json=tools_json,
        function_names=function_names,
        namespace=namespace,
        use_catalog=use_catalog,
    )
    return json.dumps(payload, indent=2)


@mcp.tool()
async def functiongemma_status() -> str:
    """Report backend, model id, catalog path, and whether weights are loaded."""
    engine = get_engine()
    store = get_catalog_store()
    cat = store.load()
    status = engine.status()
    status["catalog_path"] = str(store.path)
    status["catalog_function_count"] = len(cat.functions)
    return json.dumps(status, indent=2)


@mcp.tool()
async def functiongemma_normalize_tools(tools_json: str) -> str:
    """
    Convert MCP tool definitions to OpenAI function JSON FunctionGemma expects.

    Input: JSON array of tools with either OpenAI {type,function} shape or
    MCP {name, description, inputSchema}.
    """
    normalized = parse_tools_json(tools_json)
    return json.dumps(normalized, indent=2)


@mcp.tool()
async def functiongemma_predict_tool_calls(
    user_message: str,
    tools_json: str,
    developer_prompt: str | None = None,
    max_new_tokens: int | None = None,
) -> str:
    """
    Run FunctionGemma's tool-turn: choose tool name(s) and arguments for user_message.

    tools_json: JSON array of tool schemas (see functiongemma_normalize_tools).
    Returns JSON: {raw_text, tool_calls, assistant_text}.
    """
    tools = parse_tools_json(tools_json)
    engine = get_engine()
    result = await _in_thread(
        engine.generate_tool_turn,
        user_message,
        tools,
        developer_prompt=developer_prompt,
        max_new_tokens=max_new_tokens,
    )
    payload = {
        "raw_text": result.raw_text,
        "tool_calls": result.tool_calls,
        "assistant_text": result.assistant_text,
    }
    return json.dumps(payload, indent=2)


@mcp.tool()
async def functiongemma_summarize_tool_results(
    conversation_json: str,
    tools_json: str,
    max_new_tokens: int | None = None,
) -> str:
    """
    After tools run, produce a natural-language reply from full chat history.

    conversation_json: JSON array of chat messages (developer/user/assistant/tool roles).
    Include assistant tool_calls and tool role content per Google FunctionGemma docs.
    """
    messages: list[dict[str, Any]] = json.loads(conversation_json)
    if not isinstance(messages, list):
        raise ValueError("conversation_json must be a JSON array")
    tools = parse_tools_json(tools_json)
    engine = get_engine()
    result = await _in_thread(
        engine.generate_followup,
        messages,
        tools,
        max_new_tokens=max_new_tokens,
    )
    payload = {
        "raw_text": result.raw_text,
        "tool_calls": result.tool_calls,
        "assistant_text": result.assistant_text,
    }
    return json.dumps(payload, indent=2)


@mcp.tool()
async def functiongemma_route_for_cursor(
    user_message: str,
    tools_json: str | None = None,
    namespace: str | None = None,
) -> str:
    """
    Cursor shortcut: route using catalog (if tools_json omitted) and return functions[].

    Same as functiongemma_route with use_catalog=true. Execute each item in functions[]
    via CallDynamicTool(namespace=mcp_namespace, toolName=name, arguments=...).
    """
    payload = await _in_thread(
        run_route,
        user_message,
        tools_json=tools_json,
        namespace=namespace,
        use_catalog=True,
    )
    return json.dumps(payload, indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
