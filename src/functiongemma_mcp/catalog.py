"""Persistent registry of routable functions for Cursor and other MCP hosts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from functiongemma_mcp.config import settings

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CATALOG = _REPO_ROOT / "data" / "function_catalog.json"


class RegisteredFunction(BaseModel):
    """One callable capability FunctionGemma may route to (executed by another MCP)."""

    name: str = Field(min_length=1)
    description: str = ""
    inputSchema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
    )
    mcp_namespace: str | None = Field(
        default=None,
        description="Cursor dynamic namespace for CallDynamicTool (e.g. cursor-ide-browser)",
    )
    enabled: bool = True
    tags: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        n = v.strip()
        if not n:
            raise ValueError("name must be non-empty")
        return n


class FunctionCatalog(BaseModel):
    version: int = 1
    updated_at: str = ""
    functions: list[RegisteredFunction] = Field(default_factory=list)


def _catalog_path() -> Path:
    if settings.catalog_path:
        return Path(settings.catalog_path)
    return _DEFAULT_CATALOG


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class CatalogStore:
    def __init__(self) -> None:
        self._path = _catalog_path()

    @property
    def path(self) -> Path:
        return self._path

    def _ensure_parent(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> FunctionCatalog:
        if not self._path.is_file():
            return FunctionCatalog(updated_at=_now_iso())
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return FunctionCatalog(functions=raw, updated_at=_now_iso())
        return FunctionCatalog.model_validate(raw)

    def save(self, catalog: FunctionCatalog) -> None:
        self._ensure_parent()
        catalog.updated_at = _now_iso()
        payload = catalog.model_dump(mode="json")
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_functions(
        self,
        *,
        namespace: str | None = None,
        enabled_only: bool = True,
        tags: list[str] | None = None,
    ) -> list[RegisteredFunction]:
        cat = self.load()
        out: list[RegisteredFunction] = []
        tag_set = {t.lower() for t in (tags or [])}
        for fn in cat.functions:
            if enabled_only and not fn.enabled:
                continue
            if namespace and fn.mcp_namespace != namespace:
                continue
            if tag_set and not tag_set.intersection({t.lower() for t in fn.tags}):
                continue
            out.append(fn)
        return out

    def register(
        self,
        functions: list[RegisteredFunction],
        mode: Literal["merge", "replace"] = "merge",
    ) -> FunctionCatalog:
        cat = self.load()
        if mode == "replace":
            cat.functions = []
        by_name = {f.name: f for f in cat.functions}
        for fn in functions:
            by_name[fn.name] = fn
        cat.functions = list(by_name.values())
        self.save(cat)
        return cat

    def unregister(self, names: list[str]) -> FunctionCatalog:
        cat = self.load()
        drop = {n.strip() for n in names if n.strip()}
        cat.functions = [f for f in cat.functions if f.name not in drop]
        self.save(cat)
        return cat

    def get(self, name: str) -> RegisteredFunction | None:
        for fn in self.load().functions:
            if fn.name == name:
                return fn
        return None


def parse_functions_payload(payload: str | list[Any]) -> list[RegisteredFunction]:
    if isinstance(payload, str):
        data = json.loads(payload)
    else:
        data = payload
    if isinstance(data, dict) and "functions" in data:
        data = data["functions"]
    if not isinstance(data, list):
        raise ValueError("Expected JSON array of function definitions or {functions: [...]}")
    return [RegisteredFunction.model_validate(item) for item in data]


def functions_to_mcp_tools(functions: list[RegisteredFunction]) -> list[dict[str, Any]]:
    return [
        {
            "name": f.name,
            "description": f.description,
            "inputSchema": f.inputSchema,
            "mcp_namespace": f.mcp_namespace,
            "enabled": f.enabled,
            "tags": f.tags,
        }
        for f in functions
    ]


def enrich_executions(
    tool_calls: list[dict[str, Any]],
    functions: list[RegisteredFunction],
) -> list[dict[str, Any]]:
    by_name = {f.name: f for f in functions}
    enriched: list[dict[str, Any]] = []
    for call in tool_calls:
        name = call.get("name", "")
        reg = by_name.get(name)
        enriched.append(
            {
                "name": name,
                "arguments": call.get("arguments") or {},
                "mcp_namespace": reg.mcp_namespace if reg else None,
                "description": reg.description if reg else None,
            }
        )
    return enriched


_store: CatalogStore | None = None


def get_catalog_store() -> CatalogStore:
    global _store
    if _store is None:
        _store = CatalogStore()
    return _store
