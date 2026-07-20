"""Parse Qwen3.5 XML tool-call blocks from model output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass
class ParsedCompletion:
    text_before: str
    tool_calls: list[ToolCall]
    has_tool_call: bool


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?=</function>|</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)(?=<parameter=|</parameter>|</function>|</tool_call>|$)",
    re.DOTALL | re.IGNORECASE,
)


def _parse_function_block(name: str, body: str, raw: str) -> ToolCall:
    args: dict[str, Any] = {}
    for m in _PARAM_RE.finditer(body):
        key = m.group(1).strip()
        value = m.group(2).strip()
        value = re.sub(r"</parameter>\s*$", "", value, flags=re.IGNORECASE).strip()
        args[key] = _coerce_value(value)
    return ToolCall(name=name.strip(), arguments=args, raw=raw)


def _coerce_value(value: str) -> Any:
    if not value:
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_tool_calls(text: str) -> ParsedCompletion:
    """Extract Qwen3.5-style tool calls from assistant completion text."""
    if not text:
        return ParsedCompletion(text_before="", tool_calls=[], has_tool_call=False)

    first = _TOOL_CALL_RE.search(text)
    if not first:
        return ParsedCompletion(text_before=text, tool_calls=[], has_tool_call=False)

    text_before = text[: first.start()].rstrip()
    tool_calls: list[ToolCall] = []

    for block in _TOOL_CALL_RE.finditer(text):
        inner = block.group(1)
        fn = _FUNCTION_RE.search(inner)
        if not fn:
            continue
        tool_calls.append(_parse_function_block(fn.group(1), fn.group(2), block.group(0)))

    return ParsedCompletion(
        text_before=text_before,
        tool_calls=tool_calls,
        has_tool_call=bool(tool_calls),
    )


def format_tool_result(name: str, result: str) -> str:
    """Format tool output for the next model turn."""
    return f"<tool_response>\n{result}\n</tool_response>"


def format_assistant_tool_calls(content: str, tool_calls: list[ToolCall]) -> str:
    """Rebuild assistant message content including emitted tool_call XML."""
    parts = [content.rstrip()] if content.strip() else []
    for call in tool_calls:
        if call.raw:
            parts.append(call.raw)
        else:
            parts.append(_render_tool_call(call))
    return "\n\n".join(p for p in parts if p)


def _render_tool_call(call: ToolCall) -> str:
    lines = [f"<tool_call>", f"<function={call.name}>"]
    for key, value in call.arguments.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, indent=2)
        else:
            rendered = str(value)
        lines.append(f"<parameter={key}>")
        lines.append(rendered)
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)
