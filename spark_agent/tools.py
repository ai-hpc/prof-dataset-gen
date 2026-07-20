"""Built-in tool implementations."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from spark_agent.config import Settings
from spark_agent.sandbox import SandboxPolicy, execute_python


ToolFn = Callable[[dict[str, Any], Settings], str]


def sandbox_policy_from_settings(settings: Settings) -> SandboxPolicy:
    return SandboxPolicy(
        timeout_sec=settings.python_timeout_sec,
        max_output_bytes=settings.python_max_output_bytes,
        memory_mb=settings.sandbox_memory_mb,
        max_code_bytes=settings.sandbox_max_code_bytes,
        backend=settings.sandbox_backend,
        block_network=settings.sandbox_block_network,
        allow_numpy=settings.sandbox_allow_numpy,
    )


def python_executor(args: dict[str, Any], settings: Settings) -> str:
    code = str(args.get("code", "")).strip()
    if not code:
        return json.dumps({"error": "missing code parameter"})

    if not settings.sandbox_enabled:
        return _python_executor_unsandboxed(code, settings)

    policy = sandbox_policy_from_settings(settings)
    result = execute_python(code, policy)
    return result.to_json()


def _python_executor_unsandboxed(code: str, settings: Settings) -> str:
    """Dev-only fallback when SPARK_AGENT_SANDBOX_ENABLED=0."""
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            ["python3", path],
            capture_output=True,
            text=True,
            timeout=settings.python_timeout_sec,
        )
        return json.dumps(
            {
                "stdout": _truncate(proc.stdout, settings.python_max_output_bytes),
                "stderr": _truncate(proc.stderr, settings.python_max_output_bytes),
                "returncode": proc.returncode,
                "sandbox": {"backend": "none", "sandboxed": False},
            },
            ensure_ascii=False,
        )
    except subprocess.TimeoutExpired:
        return json.dumps({"error": f"timeout after {settings.python_timeout_sec}s"})
    except OSError as exc:
        return json.dumps({"error": str(exc)})
    finally:
        Path(path).unlink(missing_ok=True)


def web_search(args: dict[str, Any], settings: Settings) -> str:
    if settings.search_backend == "off":
        return json.dumps({"error": "web search disabled (SPARK_AGENT_SEARCH_BACKEND=off)"})

    raw_query = str(args.get("query", "")).strip()
    if not raw_query:
        return json.dumps({"error": "missing query parameter"})

    max_results = int(args.get("max_results", settings.search_max_results))
    max_results = max(1, min(max_results, 10))

    query = _normalize_search_query(raw_query)

    try:
        fetch_n = min(max_results * 3, 15)
        results = _filter_search_results(query, _run_ddgs_text_search(query, fetch_n))
        results = results[:max_results]

        if _is_rust_version_query(query) and not _has_rust_release_result(results):
            extra = _filter_search_results(
                query,
                _run_ddgs_text_search("site:blog.rust-lang.org Announcing Rust stable", 5),
            )
            results = _merge_unique_results(extra, results)[:max_results]

        payload: dict[str, Any] = {"query": query, "results": results}
        if raw_query != query:
            payload["normalized_query"] = query

        hint = _answer_hint_for_query(query, results)
        if hint:
            payload["answer_hint"] = hint

        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — surface tool errors to the model
        return json.dumps({"error": str(exc), "query": query})


def _normalize_search_query(query: str) -> str:
    q = query.strip()
    lower = q.lower()
    if re.search(r"\brust\b", lower) and "programming" not in lower and "rustc" not in lower:
        if not any(token in lower for token in ("steam", "game", "blog.rust-lang", "releases.rs")):
            q = f"Rust programming language {q}"
    return q


def _filter_search_results(query: str, results: list[dict[str, str]]) -> list[dict[str, str]]:
    if not results:
        return results

    lower_q = query.lower()
    out: list[dict[str, str]] = []
    for row in results:
        blob = " ".join((row.get("title", ""), row.get("url", ""), row.get("snippet", ""))).lower()
        if "rust" in lower_q and _is_rust_game_result(blob):
            continue
        out.append(row)

    if "rust" in lower_q:
        out.sort(key=_rust_result_rank)

    return out


def _is_rust_game_result(blob: str) -> bool:
    junk = (
        "steamdb",
        "steam charts",
        "/app/252490",
        "rust price",
        "survive another night",
        "everything wants you to die",
        "patchnotes",
    )
    return any(token in blob for token in junk)


def _rust_result_rank(row: dict[str, str]) -> tuple[int, int]:
    blob = " ".join((row.get("title", ""), row.get("url", ""))).lower()
    if "blog.rust-lang.org" in blob:
        return (0, 0)
    if "releases.rs" in blob:
        return (2, 0)
    if "github.com/rust-lang/rust/releases" in blob:
        return (3, 0)
    if "wikipedia.org/wiki/rust_(programming_language)" in blob:
        return (4, 0)
    return (5, 0)


def _is_rust_version_query(query: str) -> bool:
    lower = query.lower()
    return "rust" in lower and any(
        token in lower for token in ("version", "latest", "stable", "release")
    )


def _has_rust_release_result(results: list[dict[str, str]]) -> bool:
    for row in results:
        blob = " ".join((row.get("title", ""), row.get("url", ""))).lower()
        if "blog.rust-lang.org" in blob and "announcing rust" in blob:
            return True
        if re.search(r"rust \d+\.\d+", row.get("title", ""), re.I):
            return True
    return False


def _merge_unique_results(
    primary: list[dict[str, str]], secondary: list[dict[str, str]]
) -> list[dict[str, str]]:
    seen: set[str] = set()
    merged: list[dict[str, str]] = []
    for row in primary + secondary:
        key = row.get("url") or row.get("title", "")
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(row)
    return merged


def _extract_rust_version(text: str) -> str | None:
    m = re.search(r"Rust (\d+\.\d+\.\d+)", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"Rust (\d+\.\d+)", text, re.I)
    if m:
        return m.group(1)
    return None


def _answer_hint_for_query(query: str, results: list[dict[str, str]]) -> str | None:
    if not _is_rust_version_query(query):
        return None

    for row in results:
        for field in ("title", "snippet"):
            version = _extract_rust_version(row.get(field, ""))
            if version and "blog.rust-lang" in row.get("url", "").lower():
                return (
                    f"Prefer this over older third-party version tables: latest stable Rust "
                    f"is {version} ({row.get('title', '').strip()})."
                )

    for row in results:
        version = _extract_rust_version(row.get("title", ""))
        if version:
            return f"Latest stable Rust appears to be {version} (source: {row.get('title', '').strip()})."

    return (
        "Use blog.rust-lang.org release posts for the stable version; ignore stale "
        "releases.rs tables and Steam/game results."
    )


def _run_ddgs_text_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Search via ddgs (preferred) or legacy duckduckgo_search."""
    last_exc: Exception | None = None
    for import_name in ("ddgs", "duckduckgo_search"):
        try:
            module = __import__(import_name, fromlist=["DDGS"])
            ddgs_cls = module.DDGS
        except ImportError as exc:
            last_exc = exc
            continue

        results: list[dict[str, str]] = []
        ddgs = ddgs_cls()
        try:
            rows = ddgs.text(query, max_results=max_results)
            if hasattr(rows, "__enter__"):
                with rows as iterator:
                    rows = iterator
            for row in rows:
                results.append(
                    {
                        "title": row.get("title", ""),
                        "url": row.get("href", ""),
                        "snippet": row.get("body", ""),
                    }
                )
        finally:
            close = getattr(ddgs, "close", None)
            if callable(close):
                close()

        if results:
            return results

    if last_exc is not None:
        raise last_exc
    return []


DEFAULT_TOOLS: dict[str, ToolFn] = {
    "python_executor": python_executor,
    "web_search": web_search,
}


def _profiling_tools() -> dict[str, ToolFn]:
    from spark_agent.profiling_tools import PROFILING_TOOLS

    return PROFILING_TOOLS  # type: ignore[return-value]


def all_tools(*, include_profiling: bool = False) -> dict[str, ToolFn]:
    tools = dict(DEFAULT_TOOLS)
    if include_profiling:
        tools.update(_profiling_tools())
    return tools


def execute_tool(
    name: str,
    args: dict[str, Any],
    settings: Settings,
    *,
    include_profiling: bool = False,
) -> str:
    fn = all_tools(include_profiling=include_profiling).get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    return fn(args, settings)


def _truncate(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore") + "\n...[truncated]"
