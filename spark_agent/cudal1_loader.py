"""CUDA-L1 / KernelBench workload loader for contrastive nsys profiling.

CUDA-L1 (deepreinforce-ai/CUDA-L1) provides 250 KernelBench workloads with
reference vs RL-optimized CUDA code pairs and ground-truth speedup scores.
Ideal for training agents on contrastive profiling: profile baseline, profile
optimized, compare traces, explain speedup via kernel analysis.

Data: https://github.com/deepreinforce-ai/CUDA-L1/tree/main/optimized_cuda_code
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CUDA_L1_REPO = "https://raw.githubusercontent.com/deepreinforce-ai/CUDA-L1/main"
# H100 closest to RTX 5090 Blackwell; fallback order for other GPUs
GPU_JSON_ORDER = ("h100", "l40", "a100", "3090", "h20")


@dataclass
class CudaL1Task:
    level_id: int
    task_id: int
    ref_path: str
    custom_path: str | None
    score_default: float | None
    gpu_profile: str

    @property
    def key(self) -> str:
        return f"L{self.level_id}_T{self.task_id}"


def _cache_dir(settings_workdir: Path) -> Path:
    d = settings_workdir / "cudal1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_json(gpu: str, cache: Path) -> Path:
    dest = cache / f"{gpu}.json"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    url = f"{CUDA_L1_REPO}/optimized_cuda_code/{gpu}.json"
    urllib.request.urlretrieve(url, dest)  # noqa: S310
    return dest


def _load_entries(cache: Path, gpu: str | None = None) -> tuple[list[dict[str, Any]], str]:
    env_gpu = os.environ.get("CUDA_L1_GPU_PROFILE", "").strip()
    order = ([env_gpu] if env_gpu else []) + list(GPU_JSON_ORDER)
    seen: set[str] = set()
    for g in order:
        if not g or g in seen:
            continue
        seen.add(g)
        try:
            path = _download_json(g, cache)
            entries = []
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
            if entries:
                return entries, g
        except OSError:
            continue
    return [], ""


def _runner_script() -> str:
    return '''#!/usr/bin/env python3
"""Run a KernelBench-style workload (Model + get_inputs)."""
import sys
import torch

def main():
    path = sys.argv[1]
    warmup = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    ns = {}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), ns)  # noqa: S102
    Model = ns["Model"]
    get_inputs = ns["get_inputs"]
    get_init = ns.get("get_init_inputs", lambda: [])
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = Model(*get_init()).to(device)
    model.eval()
    inputs = [x.to(device) if hasattr(x, "to") else x for x in get_inputs()]
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs)
        torch.cuda.synchronize()
        for _ in range(iters):
            model(*inputs)
        torch.cuda.synchronize()
    print("ok", iters)

if __name__ == "__main__":
    main()
'''


def get_entry(workdir: Path, level_id: int, task_id: int) -> tuple[dict[str, Any], str] | None:
    entries, gpu = _load_entries(_cache_dir(workdir))
    entry = next((e for e in entries if e["level_id"] == level_id and e["task_id"] == task_id), None)
    if not entry:
        return None
    return entry, gpu


def prepare_task(
    workdir: Path,
    entry: dict[str, Any],
    gpu_profile: str,
    *,
    variant: str = "both",
) -> CudaL1Task:
    """Write ref/custom scripts and return paths."""
    level_id = int(entry["level_id"])
    task_id = int(entry["task_id"])
    task_dir = workdir / "cudal1" / f"L{level_id}_T{task_id}"
    task_dir.mkdir(parents=True, exist_ok=True)

    runner = task_dir / "_runner.py"
    if not runner.exists():
        runner.write_text(_runner_script(), encoding="utf-8")
        runner.chmod(0o755)

    ref_path = task_dir / "ref.py"
    ref_path.write_text(str(entry["ref_code"]), encoding="utf-8")

    custom_code = entry.get("custom_code")
    custom_path: str | None = None
    if custom_code and variant in ("both", "custom"):
        cp = task_dir / "custom.py"
        cp.write_text(str(custom_code), encoding="utf-8")
        custom_path = str(cp)

    return CudaL1Task(
        level_id=level_id,
        task_id=task_id,
        ref_path=str(ref_path),
        custom_path=custom_path,
        score_default=entry.get("score_default"),
        gpu_profile=gpu_profile,
    )


def list_tasks(
    workdir: Path,
    *,
    level: int | None = None,
    min_speedup: float = 1.2,
    limit: int = 20,
) -> list[dict[str, Any]]:
    entries, gpu = _load_entries(_cache_dir(workdir))
    if not entries:
        return []

    filtered: list[dict[str, Any]] = []
    for e in entries:
        if level is not None and e["level_id"] != level:
            continue
        score = e.get("score_default") or 0
        if not e.get("custom_code") or score < min_speedup:
            continue
        filtered.append(
            {
                "key": f"L{e['level_id']}_T{e['task_id']}",
                "level_id": e["level_id"],
                "task_id": e["task_id"],
                "score_default": round(score, 3),
                "gpu_profile": gpu,
                "has_custom": bool(e.get("custom_code")),
            }
        )
    filtered.sort(key=lambda x: x["score_default"], reverse=True)
    return filtered[:limit]


def pick_random_task(
    workdir: Path,
    rng: random.Random,
    *,
    max_level: int = 3,
    min_speedup: float = 1.3,
) -> tuple[CudaL1Task, dict[str, Any]] | None:
    entries, gpu = _load_entries(_cache_dir(workdir))
    if not entries:
        return None

    pool = [
        e
        for e in entries
        if e["level_id"] <= max_level and e.get("custom_code") and (e.get("score_default") or 0) >= min_speedup
    ]
    if not pool:
        pool = [e for e in entries if e.get("custom_code")]
    if not pool:
        return None

    entry = rng.choice(pool)
    task = prepare_task(workdir, entry, gpu)
    return task, entry


def run_command_for(task: CudaL1Task, variant: str = "ref") -> str:
    """Shell command to execute a CUDA-L1 workload for nsys profiling."""
    runner = Path(task.ref_path).parent / "_runner.py"
    script = task.ref_path if variant == "ref" else task.custom_path
    if not script:
        raise ValueError(f"variant {variant} not available for {task.key}")
    return f"python3 {runner} {script} 2 15"
