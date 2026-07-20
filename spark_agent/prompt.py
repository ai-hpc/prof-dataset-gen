"""Build chat prompts with Qwen3.5 tool instructions for SparkInfer backend."""

from __future__ import annotations

import json
from typing import Any

from spark_agent.parser import format_assistant_tool_calls, format_tool_result

TOOLS_PREAMBLE = """# Tools

You have access to the following functions:

"""

TOOLS_SUFFIX = """
If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
<parameter=example_parameter_2>
value_2
</function>
</tool_call>

Reminder:
- Function calls MUST follow the specified format: an inner <function=...> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls

Tool-use strategy:
- Don't re-issue a near-duplicate call (same intent, reworded query) after one already returned results — either extract the answer from what you have, or make a genuinely different call (new angle, a specific source, a follow-up on a promising lead).
- Stop calling tools once you can support your answer with what you've gathered; more rounds are not inherently more thorough.
- A question asking for a precise identifier (CVE ID, hash-mode number, version, spec name) is worth a web_search even without being told to verify, and even if the fact predates your training cutoff and feels familiar — that familiarity is exactly what makes misremembering or conflating it with a similarly-numbered ID easy to miss.
"""


def build_system_with_tools(system: str, tools: list[dict[str, Any]]) -> str:
    """Merge tool schemas into the system message (Qwen3.5 style)."""
    if not tools:
        return system
    tool_lines = [json.dumps(t, ensure_ascii=False) for t in tools]
    block = TOOLS_PREAMBLE + "\n".join(tool_lines) + TOOLS_SUFFIX
    if system.strip():
        return block + "\n\n" + system.strip()
    return block


def normalize_messages_for_backend(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    memory_block: str = "",
) -> list[dict[str, str]]:
    """
    Convert OpenAI-style messages (incl. tool role) into sparkinfer-compatible
    system/user/assistant messages with Qwen tool XML conventions.
    """
    out: list[dict[str, str]] = []
    system_parts: list[str] = []

    if memory_block.strip():
        system_parts.append(memory_block.strip())

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = _message_content(msg)

        if role == "system":
            system_parts.append(content)
            continue

        if role == "tool":
            name = str(msg.get("name", "tool"))
            wrapped = format_tool_result(name, content)
            out.append({"role": "user", "content": wrapped})
            continue

        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                parsed_calls = _openai_tool_calls_to_internal(tool_calls)
                content = format_assistant_tool_calls(content, parsed_calls)
            out.append({"role": "assistant", "content": content})
            continue

        out.append({"role": role, "content": content})

    system_text = "\n\n".join(p for p in system_parts if p.strip())
    if tools:
        system_text = build_system_with_tools(system_text, tools)

    if system_text.strip():
        return [{"role": "system", "content": system_text}, *out]
    return out


def _message_content(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _openai_tool_calls_to_internal(tool_calls: list[Any]) -> list:
    from spark_agent.parser import ToolCall

    parsed: list[ToolCall] = []
    for tc in tool_calls:
        fn = tc.get("function", tc) if isinstance(tc, dict) else {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"raw": raw_args}
        else:
            args = raw_args
        parsed.append(ToolCall(name=name, arguments=args))
    return parsed
