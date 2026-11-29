"""Inference backends for FunctionGemma."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

from functiongemma_mcp.config import resolved_model_source, settings
from functiongemma_mcp.parse import extract_tool_calls, has_plain_text_reply
from functiongemma_mcp.tools_schema import tools_for_hf_template


@dataclass
class GenerateResult:
    raw_text: str
    tool_calls: list[dict[str, Any]]
    assistant_text: str | None


class FunctionGemmaEngine(ABC):
    @abstractmethod
    def status(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def generate_tool_turn(
        self,
        user_message: str,
        openai_tools: list[dict[str, Any]],
        *,
        developer_prompt: str | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        ...

    @abstractmethod
    def generate_followup(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        *,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        ...


class MockEngine(FunctionGemmaEngine):
    """Lightweight backend for MCP wiring tests without GPU weights."""

    def status(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "model_id": "mock/functiongemma",
            "loaded": True,
            "note": "Set FUNCTIONGEMMA_BACKEND=transformers and install [model] extras for real inference.",
        }

    def generate_tool_turn(
        self,
        user_message: str,
        openai_tools: list[dict[str, Any]],
        *,
        developer_prompt: str | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        names = [t["function"]["name"] for t in openai_tools]
        if not names:
            return GenerateResult(
                raw_text="No tools were provided.",
                tool_calls=[],
                assistant_text="No tools were provided.",
            )
        chosen = names[0]
        tool = next(t for t in openai_tools if t["function"]["name"] == chosen)
        params = tool["function"].get("parameters") or {}
        required = params.get("required") or list((params.get("properties") or {}).keys())
        arg_name = required[0] if required else "input"
        raw = (
            f"<start_function_call>call:{chosen}"
            f"{{{arg_name}:<escape>{user_message[:120]}<escape>}}<end_function_call>"
        )
        return GenerateResult(
            raw_text=raw,
            tool_calls=extract_tool_calls(raw),
            assistant_text=None,
        )

    def generate_followup(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        *,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        return GenerateResult(
            raw_text="Tool results processed (mock).",
            tool_calls=[],
            assistant_text="Tool results processed (mock).",
        )


class TransformersEngine(FunctionGemmaEngine):
    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._model_source = resolved_model_source()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as e:
            raise RuntimeError(
                "Install model extras: pip install -e \".[model]\" "
                "and accept the license at https://huggingface.co/google/functiongemma-270m-it"
            ) from e

        token = settings.hf_token
        kwargs: dict[str, Any] = {"device_map": settings.device}
        if token:
            kwargs["token"] = token

        self._processor = AutoProcessor.from_pretrained(self._model_source, **kwargs)
        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_source,
            dtype="auto",
            **kwargs,
        )

    def status(self) -> dict[str, Any]:
        return {
            "backend": "transformers",
            "model_source": self._model_source,
            "loaded": self._model is not None,
            "device": settings.device,
        }

    def _generate_from_messages(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        max_new_tokens: int,
    ) -> str:
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None
        tools = tools_for_hf_template(openai_tools)
        inputs = self._processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = self._model.device
        inputs = inputs.to(device)
        out = self._model.generate(
            **inputs,
            pad_token_id=self._processor.eos_token_id,
            max_new_tokens=max_new_tokens,
        )
        generated = out[0][len(inputs["input_ids"][0]) :]
        return self._processor.decode(generated, skip_special_tokens=True)

    def generate_tool_turn(
        self,
        user_message: str,
        openai_tools: list[dict[str, Any]],
        *,
        developer_prompt: str | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        dev = developer_prompt or settings.developer_prompt
        messages = [
            {"role": "developer", "content": dev},
            {"role": "user", "content": user_message},
        ]
        limit = max_new_tokens or settings.max_new_tokens
        raw = self._generate_from_messages(messages, openai_tools, limit)
        calls = extract_tool_calls(raw)
        return GenerateResult(
            raw_text=raw,
            tool_calls=calls,
            assistant_text=has_plain_text_reply(raw) if not calls else None,
        )

    def generate_followup(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        *,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        limit = max_new_tokens or settings.max_new_tokens
        raw = self._generate_from_messages(messages, openai_tools, limit)
        calls = extract_tool_calls(raw)
        return GenerateResult(
            raw_text=raw,
            tool_calls=calls,
            assistant_text=has_plain_text_reply(raw) or raw,
        )


class OllamaEngine(FunctionGemmaEngine):
    """Best-effort HTTP backend when a FunctionGemma GGUF is served via Ollama."""

    def status(self) -> dict[str, Any]:
        return {
            "backend": "ollama",
            "model_id": settings.ollama_model,
            "host": settings.ollama_host,
            "loaded": True,
            "note": "Ollama path does not inject HF tool templates; use transformers for full tool schemas.",
        }

    def _chat(self, prompt: str, max_new_tokens: int) -> str:
        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_new_tokens},
        }
        with httpx.Client(timeout=120.0) as client:
            r = client.post(f"{settings.ollama_host.rstrip('/')}/api/generate", json=payload)
            r.raise_for_status()
            return r.json().get("response", "")

    def generate_tool_turn(
        self,
        user_message: str,
        openai_tools: list[dict[str, Any]],
        *,
        developer_prompt: str | None = None,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        tool_lines = "\n".join(
            f"- {t['function']['name']}: {t['function'].get('description', '')}"
            for t in openai_tools
        )
        dev = developer_prompt or settings.developer_prompt
        prompt = (
            f"{dev}\n\nAvailable tools:\n{tool_lines}\n\n"
            f"User: {user_message}\n\n"
            "Respond with FunctionGemma call syntax only."
        )
        limit = max_new_tokens or settings.max_new_tokens
        raw = self._chat(prompt, limit)
        calls = extract_tool_calls(raw)
        return GenerateResult(
            raw_text=raw,
            tool_calls=calls,
            assistant_text=has_plain_text_reply(raw) if not calls else None,
        )

    def generate_followup(
        self,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        *,
        max_new_tokens: int | None = None,
    ) -> GenerateResult:
        limit = max_new_tokens or settings.max_new_tokens
        raw = self._chat(json.dumps(messages, ensure_ascii=False), limit)
        return GenerateResult(
            raw_text=raw,
            tool_calls=extract_tool_calls(raw),
            assistant_text=has_plain_text_reply(raw) or raw,
        )


_engine: FunctionGemmaEngine | None = None


def get_engine() -> FunctionGemmaEngine:
    global _engine
    if _engine is not None:
        return _engine
    backend = settings.backend.lower().strip()
    if backend == "mock":
        _engine = MockEngine()
    elif backend == "ollama":
        _engine = OllamaEngine()
    elif backend == "transformers":
        _engine = TransformersEngine()
    else:
        raise ValueError(
            f"Unknown FUNCTIONGEMMA_BACKEND={settings.backend!r}; use mock, transformers, or ollama"
        )
    return _engine
