"""Python code sandbox for spark-agent tools."""

from __future__ import annotations

from spark_agent.sandbox.policy import SandboxPolicy
from spark_agent.sandbox.runner import SandboxResult, run_sandboxed
from spark_agent.sandbox.validator import ValidationResult, validate_python_code


def execute_python(code: str, policy: SandboxPolicy) -> SandboxResult:
    """
    Validate then run Python in an isolated subprocess.

    Pipeline:
      1. AST static analysis (block imports, exec, open, etc.)
      2. Temp directory (unique per execution)
      3. Resource limits via wrapper (CPU, memory, file size)
      4. Optional bubblewrap namespace isolation (auto-detected)
    """
    validation = validate_python_code(code, policy)
    if not validation.ok:
        return SandboxResult(
            stdout="",
            stderr="",
            returncode=1,
            backend="validator",
            sandboxed=True,
            validation_errors=validation.errors,
        )
    return run_sandboxed(code, policy)


__all__ = [
    "SandboxPolicy",
    "SandboxResult",
    "ValidationResult",
    "execute_python",
    "run_sandboxed",
    "validate_python_code",
]
