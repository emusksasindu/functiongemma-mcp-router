"""Parse FunctionGemma function-call tokens from model text."""

import re
from typing import Any


def _cast_value(raw: str) -> Any:
    v = raw.strip()
    if not v:
        return v
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    lowered = v.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return v.strip("'\"")


def extract_tool_calls(text: str) -> list[dict[str, Any]]:
    """Return [{name, arguments}] from FunctionGemma output."""
    calls: list[dict[str, Any]] = []
    pattern = re.compile(
        r"<start_function_call>call:(\w+)\{(.*?)\}<end_function_call>",
        re.DOTALL,
    )
    arg_pattern = re.compile(
        r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))",
    )
    for name, args_blob in pattern.findall(text):
        arguments: dict[str, Any] = {}
        for key, escaped, plain in arg_pattern.findall(args_blob):
            arguments[key] = _cast_value(escaped if escaped else plain)
        calls.append({"name": name, "arguments": arguments})
    return calls


def has_plain_text_reply(text: str) -> str | None:
    """If the model answered without a tool call, return trailing natural language."""
    cleaned = re.sub(
        r"<start_function_call>.*?<end_function_call>",
        "",
        text,
        flags=re.DOTALL,
    ).strip()
    return cleaned or None
