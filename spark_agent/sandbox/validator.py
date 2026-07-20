"""Static AST validation before sandbox execution."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from spark_agent.sandbox.policy import SandboxPolicy


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)


class _SandboxValidator(ast.NodeVisitor):
    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy
        self.errors: list[str] = []
        self._allow = policy.resolved_allow_imports()
        self._block = policy.resolved_block_imports()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            self._check_import(root, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root = node.module.split(".", 1)[0]
            self._check_import(root, node.lineno)
        if node.level and node.level > 0:
            self.errors.append(f"line {node.lineno}: relative imports are not allowed")

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name in self.policy.block_builtins:
            self.errors.append(f"line {node.lineno}: call to blocked builtin `{name}`")
        if name in self.policy.block_calls:
            self.errors.append(f"line {node.lineno}: call to blocked function `{name}`")
        if name == "__import__":
            self.errors.append(f"line {node.lineno}: dynamic import is not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _attr_chain(node)
        if chain and chain[0] in self._block:
            self.errors.append(
                f"line {node.lineno}: access to blocked module `{chain[0]}`"
            )
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.errors.append(f"line {node.lineno}: global is not allowed in sandbox")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.errors.append(f"line {node.lineno}: nonlocal is not allowed in sandbox")

    def _check_import(self, root: str, lineno: int) -> None:
        if root in self._block:
            self.errors.append(f"line {lineno}: import of blocked module `{root}`")
            return
        if root not in self._allow:
            self.errors.append(
                f"line {lineno}: import `{root}` not in sandbox allowlist "
                f"(allowed: {', '.join(sorted(self._allow))})"
            )


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _attr_chain(node: ast.Attribute) -> list[str]:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return list(reversed(parts))
    return []


def validate_python_code(code: str, policy: SandboxPolicy) -> ValidationResult:
    if not code.strip():
        return ValidationResult(ok=False, errors=["empty code"])
    if len(code.encode("utf-8")) > policy.max_code_bytes:
        return ValidationResult(
            ok=False,
            errors=[f"code exceeds {policy.max_code_bytes} byte limit"],
        )
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, errors=[f"syntax error: {exc}"])

    validator = _SandboxValidator(policy)
    validator.visit(tree)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    errors: list[str] = []
    for err in validator.errors:
        if err not in seen:
            seen.add(err)
            errors.append(err)
    return ValidationResult(ok=not errors, errors=errors)
