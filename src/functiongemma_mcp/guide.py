"""Agent-facing skill / workflow text for the FunctionGemma MCP."""

from __future__ import annotations

GUIDE_VERSION = "2.0.0"

TOPICS: dict[str, str] = {
    "overview": """
# FunctionGemma MCP — agent skill (overview)

**Role:** Local 270M model that picks **which MCP tool** and **which arguments** from a JSON catalog.
It does **not** execute browser, k8s, or other tools — the host agent does.

**When to use:** Repetitive routing, large tool catalogs, privacy-sensitive intents, or offloading
simple "call X with Y" decisions before the main model plans code edits.

**When not to use:** Multi-step reasoning, refactors, debugging code, or tasks with no tool schema.

**First call in a session:** `functiongemma_get_guide` (topic=`catalog`) then `functiongemma_list_functions`.
""",
    "catalog": """
# Function catalog (array of functions for Cursor)

This MCP keeps a **persistent catalog** of functions Cursor can perform. Each entry includes
`mcp_namespace` so the host knows where to execute.

## Standard flow

1. **`functiongemma_list_functions`** — Get the array (`format=mcp` or `full`). Resource: `functiongemma://catalog`.
2. **`functiongemma_register_functions`** — Sync tools from other MCPs into the catalog (merge mode).
3. **`functiongemma_route`** or **`functiongemma_route_for_cursor`** — User message → `{action, functions[]}`.
4. **Execute** — For each function: `CallDynamicTool(namespace=mcp_namespace, toolName=name, arguments=...)`.

## Catalog entry shape

```json
{
  "name": "browser_navigate",
  "description": "Open a URL in the IDE browser",
  "inputSchema": { "type": "object", "properties": { "url": { "type": "string" } }, "required": ["url"] },
  "mcp_namespace": "cursor-ide-browser",
  "enabled": true,
  "tags": ["browser"]
}
```

Seed catalog: `data/function_catalog.json` in the repo.
""",
    "cursor": """
# Cursor agent workflow

1. **Get the list** — `functiongemma_list_functions(format="mcp")` when you need the performable function array.
2. **Refresh catalog** — After discovering new MCP tools, `functiongemma_register_functions` with merge.
3. **Route** — `functiongemma_route(user_message)` (catalog) or pass `tools_json` for one-off schemas.
4. **Execute** — On `action=execute_functions`, loop `functions[]` and call `CallDynamicTool` per `mcp_namespace`.
5. **Summarize** — `functiongemma_summarize_tool_results` after tool results are appended to conversation JSON.
6. **Code edits** — Main Cursor agent; FunctionGemma only routes.

Limit active catalog to ≤20 functions per route for best accuracy.
""",
    "tools": """
# Tool reference

| Tool | Use |
|------|-----|
| `functiongemma_get_guide` | Skill doc (`topic`: catalog, cursor, tools, …) |
| `functiongemma_list_functions` | **Array of functions** for Cursor to perform |
| `functiongemma_register_functions` | Add/update catalog (merge/replace) |
| `functiongemma_unregister_functions` | Remove by name |
| `functiongemma_get_function` | Single catalog entry |
| `functiongemma_route` | **Primary router** → `functions[]` + `mcp_namespace` |
| `functiongemma_route_for_cursor` | Same as route (catalog default) |
| `functiongemma_status` | Model + catalog stats |
| `functiongemma_normalize_tools` | MCP → OpenAI function JSON |
| `functiongemma_predict_tool_calls` | Low-level model turn |
| `functiongemma_summarize_tool_results` | Post-tool natural language |

Resource: `functiongemma://catalog`
""",
    "security": """
# Security

- Validate every routed `name` against an allowlist of tools you intended to expose.
- Never pass destructive tools (delete, force push, prod deploy) without user confirmation.
- Do not put secrets in `user_message` or tool arguments returned to logs.
- `HF_TOKEN` belongs in `.env` only; not in committed `mcp.json`.
- Base FunctionGemma accuracy is limited; fine-tune for production tool catalogs.
""",
    "troubleshooting": """
# Troubleshooting

| Symptom | Fix |
|---------|-----|
| MCP server won't start | Use `E:\\Gemma\\.venv\\Scripts\\python.exe`; pin `mcp<2` |
| 401 / gated model | `HF_TOKEN` in `.env`; run `scripts/download_model.py` |
| Slow first call | Model load ~10–30s; weights in `models/functiongemma-270m-it` |
| Wrong tool picked | Reduce `tools_json` size; improve descriptions; fine-tune model |
| `mock` backend | Set `FUNCTIONGEMMA_BACKEND=transformers` in MCP env |
""",
}

FULL_GUIDE = "\n".join(
    [
        f"FunctionGemma MCP guide v{GUIDE_VERSION}\n",
        TOPICS["overview"],
        TOPICS["catalog"],
        TOPICS["cursor"],
        TOPICS["tools"],
        TOPICS["security"],
        TOPICS["troubleshooting"],
    ]
)


def get_guide(topic: str | None = None) -> str:
    if not topic or topic.strip().lower() in ("all", "full", ""):
        return FULL_GUIDE.strip()
    key = topic.strip().lower()
    if key not in TOPICS:
        available = ", ".join(sorted(TOPICS.keys()))
        return (
            f"Unknown topic '{topic}'. Available: {available}, or omit topic for full guide.\n\n"
            + TOPICS["overview"].strip()
        )
    return TOPICS[key].strip()
