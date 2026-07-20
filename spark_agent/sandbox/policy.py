"""Sandbox security policy."""

from __future__ import annotations

from dataclasses import dataclass, field


# Modules safe for math / verification tasks (Qwythos-style agent use).
DEFAULT_ALLOW_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "decimal",
        "fractions",
        "statistics",
        "random",
        "json",
        "re",
        "itertools",
        "functools",
        "collections",
        "datetime",
        "time",
        "hashlib",
        "string",
        "typing",
        "dataclasses",
        "enum",
        "numbers",
        "operator",
        "copy",
        "bisect",
        "heapq",
        "array",
        "uuid",
    }
)

# Always blocked — filesystem, process, network, dynamic code loading.
DEFAULT_BLOCK_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "ssl",
        "ctypes",
        "multiprocessing",
        "threading",
        "signal",
        "pty",
        "tty",
        "fcntl",
        "mmap",
        "resource",
        "importlib",
        "pickle",
        "shelve",
        "dbm",
        "sqlite3",
        "tempfile",
        "shutil",
        "glob",
        "pathlib",
        "io",
        "code",
        "codeop",
        "runpy",
        "builtins",
        "__builtin__",
        "pip",
        "site",
        "ensurepip",
        "venv",
        "zipimport",
        "pkgutil",
        "inspect",
        "ast",
        "dis",
        "gc",
        "weakref",
        "traceback",
        "faulthandler",
        "atexit",
        "winreg",
        "msvcrt",
        "posix",
        "pwd",
        "grp",
        "termios",
        "select",
        "selectors",
        "asyncio",
        "concurrent",
        "xmlrpc",
        "webbrowser",
        "tkinter",
        "matplotlib",
        "numpy",  # heavy; allow via policy override if needed
        "pandas",
        "requests",
        "httpx",
        "aiohttp",
    }
)

DEFAULT_BLOCK_BUILTINS: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "memoryview",
    }
)

DEFAULT_BLOCK_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
    }
)


@dataclass
class SandboxPolicy:
    """Resource and security limits for python_executor."""

    timeout_sec: int = 12
    max_output_bytes: int = 65536
    memory_mb: int = 256
    max_code_bytes: int = 32_768
    allow_imports: frozenset[str] = field(default_factory=lambda: DEFAULT_ALLOW_IMPORTS)
    block_imports: frozenset[str] = field(default_factory=lambda: DEFAULT_BLOCK_IMPORTS)
    block_builtins: frozenset[str] = field(default_factory=lambda: DEFAULT_BLOCK_BUILTINS)
    block_calls: frozenset[str] = field(default_factory=lambda: DEFAULT_BLOCK_CALLS)
    backend: str = "auto"  # auto | subprocess | bubblewrap
    block_network: bool = True
    allow_numpy: bool = False

    def resolved_allow_imports(self) -> frozenset[str]:
        allowed = set(self.allow_imports)
        if self.allow_numpy:
            allowed.add("numpy")
        return frozenset(allowed)

    def resolved_block_imports(self) -> frozenset[str]:
        blocked = set(self.block_imports)
        if self.allow_numpy:
            blocked.discard("numpy")
        return frozenset(blocked)
