"""Isolated subprocess execution with resource limits."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from spark_agent.sandbox.policy import SandboxPolicy

_WRAPPER_SOURCE = textwrap.dedent(
    '''
    import json
    import os
    import runpy
    import sys
    import traceback

    def _apply_limits():
        try:
            import resource
            cpu = int(os.environ.get("SPARK_SANDBOX_CPU_SEC", "12"))
            mem_mb = int(os.environ.get("SPARK_SANDBOX_MEM_MB", "256"))
            out_bytes = int(os.environ.get("SPARK_SANDBOX_OUT_BYTES", "65536"))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_FSIZE, (out_bytes, out_bytes))
            resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        except Exception:
            pass

    def main():
        _apply_limits()
        script = os.environ["SPARK_SANDBOX_SCRIPT"]
        try:
            runpy.run_path(script, run_name="__main__")
            rc = 0
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception:
            traceback.print_exc()
            rc = 1
        sys.exit(rc)

    if __name__ == "__main__":
        main()
    '''
).strip()


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    backend: str
    sandboxed: bool = True
    validation_errors: list[str] | None = None

    def to_json(self) -> str:
        payload: dict = {
            "stdout": self.stdout,
            "stderr": self.stderr,
            "returncode": self.returncode,
            "sandbox": {
                "backend": self.backend,
                "sandboxed": self.sandboxed,
            },
        }
        if self.validation_errors:
            payload["validation_errors"] = self.validation_errors
        return json.dumps(payload, ensure_ascii=False)


def _truncate(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore") + "\n...[truncated]"


def _find_bubblewrap() -> str | None:
    return shutil.which("bwrap")


def _lib_binds() -> list[str]:
    """--ro-bind flags for whichever of these exist on the host.

    Shared by the probe and the real sandbox command so they can't drift —
    a probe that binds less than the real invocation gives a false negative
    (reports bubblewrap unusable when the actual run would have worked,
    because a dynamically-linked binary's ELF interpreter — ld.so, normally
    under /lib or /lib64 — isn't reachable and exec fails with ENOENT).
    """
    flags: list[str] = []
    for lib in ("/lib", "/lib64", "/lib/x86_64-linux-gnu"):
        if os.path.isdir(lib):
            flags.extend(["--ro-bind", lib, lib])
    return flags


def _bubblewrap_usable() -> bool:
    """True when bwrap exists and can create a namespace (needs user ns or root)."""
    bwrap = _find_bubblewrap()
    if not bwrap:
        return False
    cmd = [
        bwrap,
        "--die-with-parent",
        "--unshare-user-try",
        "--ro-bind",
        "/usr",
        "/usr",
        *_lib_binds(),
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "/usr/bin/true",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=5)
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _python_interpreter_binds(python: str) -> list[str]:
    """--ro-bind flags so the given `python` executable is reachable inside the
    sandbox. `/usr`, the lib dirs, and the workdir are bound elsewhere, but a
    virtualenv interpreter (e.g. `<project>/.venv/bin/python3`) lives outside
    all of those — without this, bwrap fails with `execvp <path>: No such file
    or directory` even though the path exists on the host.
    """
    seen: set[str] = set()
    flags: list[str] = []

    def add(path: str) -> None:
        # Skip anything already covered by the /usr bind (or duplicates).
        if path in seen or path == "/" or path.startswith("/usr"):
            return
        if not os.path.exists(path):
            return
        seen.add(path)
        flags.extend(["--ro-bind", path, path])

    # A venv interpreter is usually `<root>/bin/pythonX.Y`; bind the whole
    # root (not just the binary) so stdlib/site-packages resolve too.
    venv_root = os.path.dirname(os.path.dirname(python))
    if os.path.isfile(os.path.join(venv_root, "pyvenv.cfg")):
        add(venv_root)

    # `python` may itself be a symlink (venvs commonly symlink to a system
    # interpreter) — bind the real target's directory as well.
    real = os.path.realpath(python)
    if real != python:
        add(os.path.dirname(real))

    # Last resort: whatever directory `python` sits in directly.
    add(os.path.dirname(python))

    return flags


def _resolve_backend(policy: SandboxPolicy) -> str:
    if policy.backend == "bubblewrap":
        if not _bubblewrap_usable():
            raise RuntimeError("bubblewrap (bwrap) not available or lacks user namespace permissions")
        return "bubblewrap"
    if policy.backend == "subprocess":
        return "subprocess"
    # auto — prefer bubblewrap only when probe succeeds
    return "bubblewrap" if _bubblewrap_usable() else "subprocess"


def _minimal_env(policy: SandboxPolicy, script_path: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SPARK_SANDBOX_SCRIPT": script_path,
        "SPARK_SANDBOX_CPU_SEC": str(policy.timeout_sec),
        "SPARK_SANDBOX_MEM_MB": str(policy.memory_mb),
        "SPARK_SANDBOX_OUT_BYTES": str(policy.max_output_bytes),
    }
    # Keep HOME for some stdlib paths but point to sandbox tmp.
    return env


def _build_bwrap_cmd(policy: SandboxPolicy, python: str, wrapper: str, workdir: str) -> list[str]:
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--tmpfs",
        "/tmp",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        workdir,
        workdir,
        "--chdir",
        workdir,
        "--setenv",
        "SPARK_SANDBOX_SCRIPT",
        f"{workdir}/user_code.py",
        "--setenv",
        "SPARK_SANDBOX_CPU_SEC",
        str(policy.timeout_sec),
        "--setenv",
        "SPARK_SANDBOX_MEM_MB",
        str(policy.memory_mb),
        "--setenv",
        "SPARK_SANDBOX_OUT_BYTES",
        str(policy.max_output_bytes),
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
    ]
    cmd.extend(_lib_binds())
    cmd.extend(_python_interpreter_binds(python))
    if os.path.isdir("/etc"):
        cmd.extend(["--ro-bind", "/etc", "/etc"])
    if policy.block_network:
        pass  # --unshare-all already drops network namespace
    cmd.extend([python, wrapper])
    return cmd


def run_sandboxed(code: str, policy: SandboxPolicy) -> SandboxResult:
    backend = _resolve_backend(policy)
    python = sys.executable

    with tempfile.TemporaryDirectory(prefix="spark-sandbox-") as tmp:
        workdir = tmp
        user_script = Path(workdir) / "user_code.py"
        wrapper_script = Path(workdir) / "_wrapper.py"
        user_script.write_text(code, encoding="utf-8")
        wrapper_script.write_text(_WRAPPER_SOURCE, encoding="utf-8")

        try:
            if backend == "bubblewrap":
                cmd = _build_bwrap_cmd(policy, python, str(wrapper_script), workdir)
                env = None
            else:
                cmd = [python, str(wrapper_script)]
                env = _minimal_env(policy, str(user_script))

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=policy.timeout_sec + 2,
                cwd=workdir,
                env=env,
            )
            return SandboxResult(
                stdout=_truncate(proc.stdout, policy.max_output_bytes),
                stderr=_truncate(proc.stderr, policy.max_output_bytes),
                returncode=proc.returncode,
                backend=backend,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _truncate(exc.stdout or "", policy.max_output_bytes)
            stderr = _truncate(
                (exc.stderr or "") + f"\n[sandbox] timeout after {policy.timeout_sec}s",
                policy.max_output_bytes,
            )
            return SandboxResult(
                stdout=stdout,
                stderr=stderr,
                returncode=124,
                backend=backend,
            )
        except OSError as exc:
            return SandboxResult(
                stdout="",
                stderr=str(exc),
                returncode=1,
                backend=backend,
            )
