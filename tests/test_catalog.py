import json
import tempfile
from pathlib import Path

import pytest

from functiongemma_mcp.catalog import CatalogStore, RegisteredFunction, parse_functions_payload
from functiongemma_mcp.routing import list_functions_response, run_route


@pytest.fixture
def temp_catalog(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.json"
        from functiongemma_mcp import catalog as catalog_mod
        from functiongemma_mcp.config import settings

        monkeypatch.setattr(settings, "catalog_path", str(path))
        catalog_mod._store = None
        yield path
        catalog_mod._store = None


def test_register_and_list(temp_catalog):
    store = CatalogStore()
    store.register(
        [
            RegisteredFunction(
                name="demo_tool",
                description="Demo",
                inputSchema={"type": "object", "properties": {"x": {"type": "string"}}},
                mcp_namespace="demo-ns",
            )
        ]
    )
    raw = list_functions_response(format="mcp")
    data = json.loads(raw)
    assert data["count"] == 1
    assert data["functions"][0]["name"] == "demo_tool"
    assert data["functions"][0]["mcp_namespace"] == "demo-ns"


def test_parse_wrapper_object():
    payload = '{"functions": [{"name": "a", "description": "", "inputSchema": {"type": "object"}}]}'
    fns = parse_functions_payload(payload)
    assert fns[0].name == "a"


def test_route_mock(monkeypatch, temp_catalog):
    monkeypatch.setenv("FUNCTIONGEMMA_BACKEND", "mock")
    from functiongemma_mcp import engine as engine_mod
    from functiongemma_mcp.config import settings

    monkeypatch.setattr(settings, "backend", "mock")
    engine_mod._engine = None
    store = CatalogStore()
    store.register(
        [
            RegisteredFunction(
                name="browser_navigate",
                description="nav",
                inputSchema={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
                mcp_namespace="cursor-ide-browser",
            )
        ]
    )
    out = run_route("go to example.com", use_catalog=True)
    assert out["action"] == "execute_functions"
    assert out["functions"][0]["mcp_namespace"] == "cursor-ide-browser"
