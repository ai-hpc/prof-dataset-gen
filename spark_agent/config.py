"""Runtime configuration."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SPARK_AGENT_", env_file=".env", extra="ignore")

    # SparkInfer backend (OpenAI-compatible)
    backend_url: str = "http://127.0.0.1:8080/v1"
    backend_api_key: str = ""
    backend_model: str = "qwythos"

    # Agent loop
    max_tool_rounds: int = 8
    default_max_tokens: int = 2048
    enable_thinking: bool = True
    thinking_budget_tokens: int = 512

    # Tools
    python_timeout_sec: int = 12
    python_max_output_bytes: int = 65536
    search_max_results: int = 5
    search_backend: str = "ddg"  # ddg | off

    # Python sandbox
    sandbox_enabled: bool = True
    sandbox_backend: str = "auto"  # auto | subprocess | bubblewrap
    sandbox_memory_mb: int = 256
    sandbox_max_code_bytes: int = 32768
    sandbox_block_network: bool = True
    sandbox_allow_numpy: bool = False

    # Memory (4-tier)
    memory_dir: Path = Path.home() / ".spark-agent" / "memory"
    session_keep_turns: int = 24
    enable_semantic_cache: bool = True
    semantic_cache_threshold: float = 0.82
    enable_episodic_cache: bool = True
    enable_experience_memory: bool = True
    enable_observability: bool = True

    # Profiling dataset generation
    prof_workdir: Path = Path("/tmp/spark-prof-dataset")
    prof_min_quality: float = 0.55
    prof_max_rounds: int = 10
    prof_sandbox_enabled: bool = False  # profiling tools need subprocess + GPU access

    # Server
    host: str = "0.0.0.0"
    port: int = 8090


def get_settings() -> Settings:
    return Settings()
