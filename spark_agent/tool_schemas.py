"""Default OpenAI tool schemas exposed to the model."""

from __future__ import annotations

from typing import Any

DEFAULT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python_executor",
            "description": (
                "Execute Python 3 in a sandbox (AST-validated, resource-limited). "
                "Use for exact math, verification, and small scripts. "
                "Only allowlisted imports (math, json, statistics, …) are permitted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to run",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current information: releases, CVEs, news, facts. "
                "Use when the answer depends on data after your training cutoff, OR when the question "
                "asks for a precise identifier (CVE ID, hash-mode number, version, spec name) — verify "
                "these even if the underlying fact is old and feels well-known, since specific "
                "numeric/alphanumeric IDs are easy to misremember or conflate with a similarly-numbered "
                "but unrelated one (this happens even for famous, heavily-documented cases). "
                "Disambiguate ambiguous terms in the query (e.g. 'Rust programming language' not 'Rust'). "
                "For precise identifiers, weigh results from authoritative primary sources (vendor "
                "advisories, NVD/CISA, official trackers) over secondary blogs or aggregators. "
                "If a query doesn't return what you need, change the angle (different terms, a specific "
                "source, a follow-up on a promising result) rather than re-running a near-identical query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (1-10)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def merge_tool_schemas(request_tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Use request tools when provided; otherwise fall back to built-ins."""
    if request_tools:
        return request_tools
    return list(DEFAULT_TOOL_SCHEMAS)
