# FunctionGemma MCP

Local [FunctionGemma](https://deepmind.google/models/gemma/functiongemma/) routing for **Cursor** and any MCP host. The server does **not** replace Cursor’s main agent; it answers: *which tool and which arguments?* from a tool catalog you pass in JSON.

## Tools exposed

| Tool | Purpose |
|------|---------|
| `functiongemma_get_guide` | **Agent skill** — workflow for Cursor (call first) |
| `functiongemma_list_functions` | **Array of functions** Cursor can perform (catalog) |
| `functiongemma_register_functions` | Add/update catalog (`data/function_catalog.json`) |
| `functiongemma_route` | Route user message → `functions[]` with `mcp_namespace` |
| `functiongemma_status` | Backend, model id, load state |
| `functiongemma_normalize_tools` | MCP → OpenAI function JSON |
| `functiongemma_predict_tool_calls` | Full model turn + parsed calls |
| `functiongemma_summarize_tool_results` | Second turn after tool execution |
| `functiongemma_route_for_cursor` | Short `{action, tool_calls}` for agents |

## Setup

1. Accept the model license on [Hugging Face](https://huggingface.co/google/functiongemma-270m-it).
2. Install (from repo root):

```powershell
cd functiongemma-mcp-router
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
```

Use **`python -m pip`** (not `pip.exe` alone). Skip `pip install -U pip` if Windows reports the file is locked.

### Download the real model (gated on Hugging Face)

1. Accept the license: [google/functiongemma-270m-it](https://huggingface.co/google/functiongemma-270m-it)
2. Copy `.env.example` → `.env` and set `HF_TOKEN=hf_...`
3. Run:

```powershell
.\.venv\Scripts\python.exe scripts\download_model.py
```

Weights land in `models\functiongemma-270m-it` and are picked up automatically.

3. Set `HF_TOKEN` (or `huggingface-cli login`).
4. Add MCP config — see `examples/cursor-mcp.json`. Merge into Cursor **Settings → MCP** or `.cursor/mcp.json`.

### Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `FUNCTIONGEMMA_BACKEND` | `transformers` | `transformers`, `ollama`, or `mock` |
| `FUNCTIONGEMMA_MODEL_ID` | `google/functiongemma-270m-it` | HF model id |
| `FUNCTIONGEMMA_MAX_NEW_TOKENS` | `256` | Generation limit |
| `FUNCTIONGEMMA_DEVICE` | `auto` | HF `device_map` |
| `HF_TOKEN` | — | Hugging Face token |
| `FUNCTIONGEMMA_OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama API |
| `FUNCTIONGEMMA_OLLAMA_MODEL` | `functiongemma` | Ollama model name |

Use `FUNCTIONGEMMA_BACKEND=mock` to verify Cursor wiring without downloading weights.

## Cursor workflow

1. Main agent collects tool schemas from other MCP servers (or a cached catalog).
2. Call `functiongemma_route_for_cursor` with `user_message` + `tools_json`.
3. Execute returned `tool_calls` via normal MCP (`CallDynamicTool` / host tools).
4. Optionally call `functiongemma_summarize_tool_results` with the updated conversation.

Example tool list: `examples/sample-tools.json`.

## Run manually

```bash
set PYTHONPATH=.\src
set FUNCTIONGEMMA_BACKEND=mock
python -m functiongemma_mcp
```

## References

- [FunctionGemma overview](https://deepmind.google/models/gemma/functiongemma/)
- [Full calling sequence (Google)](https://ai.google.dev/gemma/docs/functiongemma/full-function-calling-sequence-with-functiongemma)
