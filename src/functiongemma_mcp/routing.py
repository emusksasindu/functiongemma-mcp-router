"""Shared routing helpers for catalog + FunctionGemma engine."""

from __future__ import annotations

import json
from typing import Any

from functiongemma_mcp.catalog import (
    RegisteredFunction,
    enrich_executions,
    functions_to_mcp_tools,
    get_catalog_store,
)
from functiongemma_mcp.engine import GenerateResult, get_engine
from functiongemma_mcp.tools_schema import mcp_tool_list_to_openai, parse_tools_json


def resolve_openai_tools(
    tools_json: str | None,
    catalog_functions: list[RegisteredFunction] | None,
) -> list[dict[str, Any]]:
    from_tools = parse_tools_json(tools_json)
    if from_tools:
        return from_tools
    if not catalog_functions:
        raise ValueError(
            "No tools available: pass tools_json or register functions via "
            "functiongemma_register_functions / functiongemma_list_functions"
        )
    return mcp_tool_list_to_openai(functions_to_mcp_tools(catalog_functions))


def run_route(
    user_message: str,
    *,
    tools_json: str | None = None,
    function_names: list[str] | None = None,
    namespace: str | None = None,
    use_catalog: bool = True,
) -> dict[str, Any]:
    store = get_catalog_store()
    catalog_fns: list[RegisteredFunction] = []
    if use_catalog:
        catalog_fns = store.list_functions(namespace=namespace, enabled_only=True)
        if function_names:
            allow = set(function_names)
            catalog_fns = [f for f in catalog_fns if f.name in allow]

    openai_tools = resolve_openai_tools(tools_json, catalog_fns if use_catalog else None)
    engine = get_engine()
    result: GenerateResult = engine.generate_tool_turn(user_message, openai_tools)

    registry = catalog_fns if catalog_fns else []
    if not registry and tools_json:
        registry = [
            RegisteredFunction(
                name=t["function"]["name"],
                description=t["function"].get("description", ""),
                inputSchema=t["function"].get("parameters") or {"type": "object", "properties": {}},
            )
            for t in openai_tools
        ]

    functions = enrich_executions(result.tool_calls, registry)

    if result.tool_calls:
        return {
            "action": "execute_functions",
            "functions": functions,
            "tool_calls": result.tool_calls,
            "raw_text": result.raw_text,
            "catalog_count": len(registry),
        }
    return {
        "action": "respond",
        "message": result.assistant_text or result.raw_text,
        "functions": [],
        "tool_calls": [],
        "raw_text": result.raw_text,
    }


def list_functions_response(
    *,
    namespace: str | None = None,
    enabled_only: bool = True,
    tags_json: str | None = None,
    format: str = "full",
) -> str:
    tags: list[str] | None = None
    if tags_json:
        tags = json.loads(tags_json)
        if not isinstance(tags, list):
            raise ValueError("tags_json must be a JSON array of strings")

    store = get_catalog_store()
    cat = store.load()
    fns = store.list_functions(namespace=namespace, enabled_only=enabled_only, tags=tags)
    mcp_tools = functions_to_mcp_tools(fns)

    if format == "openai":
        body: Any = mcp_tool_list_to_openai(mcp_tools)
    elif format == "mcp":
        body = mcp_tools
    else:
        body = [f.model_dump(mode="json") for f in fns]

    return json.dumps(
        {
            "functions": body,
            "count": len(fns),
            "catalog_version": cat.version,
            "updated_at": cat.updated_at,
            "format": format,
        },
        indent=2,
    )
