"""NVIDIA profiling tools (nsys / ncu) for GPU performance analysis.

Inspired by open-source MCP servers:
  - korovkoalexander/nsys_profiler_mcp (Nsight Systems)
  - onlyxItachi/PerfDigest-MCP (Nsight Compute digests)
  - GindaChen/nsys-ai (nsys report analysis)

Implemented as direct spark-agent tools (Qwythos XML format) for autonomous
dataset generation without a separate MCP transport layer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from spark_agent.config import Settings

_NSYS_REPORTS = (
    "cuda_gpu_kern_sum",
    "cuda_gpu_mem_size_sum",
    "cuda_api_sum",
    "nvtx_sum",
    "osrt_sum",
)

_MAX_OUTPUT = 48_000


def _cuda_bin() -> str:
    for candidate in ("/usr/local/cuda/bin", "/usr/local/cuda-12.8/bin", "/usr/local/cuda-12/bin"):
        if (Path(candidate) / "nsys").exists():
            return candidate
    return ""


def _env() -> dict[str, str]:
    env = os.environ.copy()
    cuda = _cuda_bin()
    if cuda:
        env["PATH"] = f"{cuda}:{env.get('PATH', '')}"
    return env


def _truncate(text: str, limit: int = _MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _run(cmd: list[str], *, timeout: int, cwd: str | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=_env(),
        )
        return {
            "returncode": proc.returncode,
            "stdout": _truncate(proc.stdout),
            "stderr": _truncate(proc.stderr),
            "cmd": " ".join(cmd),
        }
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout}s", "cmd": " ".join(cmd)}
    except OSError as exc:
        return {"error": str(exc), "cmd": " ".join(cmd)}


def _work_dir(settings: Settings) -> Path:
    base = Path(os.environ.get("SPARK_AGENT_PROF_WORKDIR", settings.memory_dir / "profiling"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def nsys_profile(args: dict[str, Any], settings: Settings) -> str:
    """Profile a command with NVIDIA Nsight Systems."""
    command = str(args.get("command", "")).strip()
    if not command:
        return json.dumps({"error": "missing command parameter"})

    trace_name = str(args.get("trace_name", f"trace_{uuid.uuid4().hex[:8]}"))
    duration_limit = int(args.get("duration_limit_sec", 60))
    duration_limit = max(5, min(duration_limit, 180))
    work = _work_dir(settings) / trace_name
    work.mkdir(parents=True, exist_ok=True)
    rep_path = work / f"{trace_name}.nsys-rep"

    cmd = [
        "nsys",
        "profile",
        "-o",
        str(work / trace_name),
        "--force-overwrite=true",
        "--stats=true",
        "--duration",
        str(duration_limit),
        "bash",
        "-lc",
        command,
    ]
    result = _run(cmd, timeout=duration_limit + 30)
    payload: dict[str, Any] = {
        "trace_name": trace_name,
        "report_path": str(rep_path) if rep_path.exists() else None,
        "work_dir": str(work),
        **result,
    }
    if rep_path.exists():
        payload["status"] = "ok"
    elif result.get("returncode") == 0:
        payload["status"] = "ok_no_rep"
    else:
        payload["status"] = "failed"
    return json.dumps(payload, ensure_ascii=False)


def nsys_analyze(args: dict[str, Any], settings: Settings) -> str:
    """Extract stats from an nsys report (.nsys-rep or .sqlite)."""
    report_path = str(args.get("report_path", "")).strip()
    if not report_path:
        trace_name = str(args.get("trace_name", "")).strip()
        if trace_name:
            report_path = str(_work_dir(settings) / trace_name / f"{trace_name}.nsys-rep")
        else:
            return json.dumps({"error": "missing report_path or trace_name"})

    path = Path(report_path)
    if not path.exists():
        return json.dumps({"error": f"report not found: {report_path}"})

    report = str(args.get("report", "cuda_gpu_kern_sum")).strip()
    if report not in _NSYS_REPORTS:
        report = "cuda_gpu_kern_sum"

    cmd = [
        "nsys",
        "stats",
        f"--report={report}",
        "--force-export=true",
        str(path),
    ]
    result = _run(cmd, timeout=90)
    return json.dumps(
        {
            "report_path": str(path),
            "report_type": report,
            **result,
        },
        ensure_ascii=False,
    )


def nsys_list_traces(args: dict[str, Any], settings: Settings) -> str:
    """List available nsys traces in the profiling work directory."""
    work = _work_dir(settings)
    traces: list[dict[str, str]] = []
    for rep in sorted(work.glob("**/*.nsys-rep")):
        traces.append(
            {
                "trace_name": rep.parent.name,
                "report_path": str(rep),
                "size_mb": f"{rep.stat().st_size / 1_048_576:.2f}",
            }
        )
    return json.dumps({"work_dir": str(work), "traces": traces[-20:]}, ensure_ascii=False)


def ncu_profile(args: dict[str, Any], settings: Settings) -> str:
    """Profile a command with NVIDIA Nsight Compute (kernel-level metrics)."""
    command = str(args.get("command", "")).strip()
    if not command:
        return json.dumps({"error": "missing command parameter"})

    if not shutil.which("ncu", path=_env().get("PATH", "")):
        return json.dumps(
            {
                "error": "ncu not found in PATH",
                "hint": "Install Nsight Compute or add /usr/local/cuda/bin to PATH",
            }
        )

    trace_name = str(args.get("trace_name", f"ncu_{uuid.uuid4().hex[:8]}"))
    kernel_regex = str(args.get("kernel_regex", "")).strip()
    work = _work_dir(settings) / trace_name
    work.mkdir(parents=True, exist_ok=True)
    rep_path = work / f"{trace_name}.ncu-rep"

    cmd = [
        "ncu",
        "--set",
        str(args.get("metric_set", "speed_of_light")),
        "-o",
        str(work / trace_name),
        "--force-overwrite",
    ]
    if kernel_regex:
        cmd.extend(["--kernel-name", kernel_regex])
    cmd.extend(["bash", "-lc", command])

    result = _run(cmd, timeout=int(args.get("timeout_sec", 120)))
    payload: dict[str, Any] = {
        "trace_name": trace_name,
        "report_path": str(rep_path) if rep_path.exists() else None,
        "work_dir": str(work),
        **result,
    }
    stderr = str(result.get("stderr", ""))
    if "ERR_NVGPUCTRPERM" in stderr:
        payload["permission_error"] = True
        payload["hint"] = (
            "GPU performance counter access denied. Use nsys_profile for timeline analysis, "
            "or run: sudo ncu --mode=launch --set full <cmd> with CAP_SYS_ADMIN."
        )
    return json.dumps(payload, ensure_ascii=False)


def ncu_analyze(args: dict[str, Any], settings: Settings) -> str:
    """Export NCU metrics to CSV and return a compact kernel summary."""
    report_path = str(args.get("report_path", "")).strip()
    if not report_path:
        trace_name = str(args.get("trace_name", "")).strip()
        if trace_name:
            report_path = str(_work_dir(settings) / trace_name / f"{trace_name}.ncu-rep")
        else:
            return json.dumps({"error": "missing report_path or trace_name"})

    path = Path(report_path)
    if not path.exists():
        return json.dumps({"error": f"report not found: {report_path}"})

    csv_path = path.with_suffix(".csv")
    cmd = ["ncu", "--import", str(path), "--csv", "--page", "details"]
    result = _run(cmd, timeout=90)
    if result.get("returncode") == 0 and result.get("stdout"):
        csv_path.write_text(result["stdout"], encoding="utf-8")
        summary = _summarize_ncu_csv(result["stdout"])
        return json.dumps(
            {
                "report_path": str(path),
                "csv_path": str(csv_path),
                "kernel_summary": summary,
                **result,
            },
            ensure_ascii=False,
        )
    return json.dumps({"report_path": str(path), **result}, ensure_ascii=False)


def _summarize_ncu_csv(csv_text: str) -> list[dict[str, str]]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    if len(lines) < 2:
        return []
    headers = [h.strip() for h in lines[0].split(",")]
    summaries: list[dict[str, str]] = []
    for row in lines[1:6]:
        cols = row.split(",")
        if len(cols) < len(headers):
            continue
        data = dict(zip(headers, cols))
        summaries.append(
            {
                "kernel": data.get("Kernel Name", data.get("Kernel", "unknown"))[:120],
                "duration_ns": data.get("Duration", data.get("gpu__time_duration.sum", "")),
                "sm_efficiency": data.get("SM [%]", data.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", "")),
                "memory_throughput": data.get("Memory Throughput [GB/s]", ""),
            }
        )
    return summaries


def write_cuda_script(args: dict[str, Any], settings: Settings) -> str:
    """Write a Python/CUDA script to the profiling workdir for subsequent profiling."""
    code = str(args.get("code", "")).strip()
    if not code:
        return json.dumps({"error": "missing code parameter"})

    script_name = str(args.get("script_name", f"bench_{uuid.uuid4().hex[:8]}.py"))
    if not script_name.endswith(".py"):
        script_name += ".py"

    work = _work_dir(settings) / "scripts"
    work.mkdir(parents=True, exist_ok=True)
    script_path = work / script_name
    script_path.write_text(code, encoding="utf-8")
    script_path.chmod(0o755)

    return json.dumps(
        {
            "script_path": str(script_path),
            "run_command": f"python3 {script_path}",
            "lines": len(code.splitlines()),
        },
        ensure_ascii=False,
    )


def list_profiling_targets(args: dict[str, Any], settings: Settings) -> str:
    """Return known profiling target commands available on this machine."""
    targets: list[dict[str, str]] = []
    work = _work_dir(settings)

    try:
        from spark_agent.cudal1_loader import list_tasks

        for t in list_tasks(work, limit=8):
            targets.append(
                {
                    "name": f"cudal1_{t['key']}",
                    "command": "(use cudal1_prepare_task to get run commands)",
                    "description": (
                        f"CUDA-L1 KernelBench L{t['level_id']} task {t['task_id']} "
                        f"(reported {t['score_default']}x speedup on {t['gpu_profile']})"
                    ),
                }
            )
    except Exception:
        pass

    pytorch_snippet = (
        'python3 -c "import torch; x=torch.randn(4096,4096,device=\'cuda\'); '
        "y=torch.randn(4096,4096,device='cuda'); "
        '[z:=x@y for _ in range(20)]; torch.cuda.synchronize(); print(z[0,0].item())"'
    )
    targets.append(
        {
            "name": "pytorch_matmul_4k",
            "command": pytorch_snippet,
            "description": "CUTLASS-backed GEMM kernels, good for nsys kernel summary",
        }
    )

    scripts_dir = work / "scripts"
    for script in sorted(scripts_dir.glob("*.py"))[-10:]:
        targets.append(
            {
                "name": script.stem,
                "command": f"python3 {script}",
                "description": f"Previously generated script ({script.stat().st_size} bytes)",
            }
        )

    return json.dumps({"targets": targets}, ensure_ascii=False)


def cudal1_list_tasks(args: dict[str, Any], settings: Settings) -> str:
    """List CUDA-L1 KernelBench tasks with ground-truth speedup scores."""
    from spark_agent.cudal1_loader import list_tasks

    level = args.get("level")
    level_int = int(level) if level is not None else None
    min_speedup = float(args.get("min_speedup", 1.2))
    limit = int(args.get("limit", 15))
    tasks = list_tasks(_work_dir(settings), level=level_int, min_speedup=min_speedup, limit=limit)
    return json.dumps({"tasks": tasks, "source": "deepreinforce-ai/CUDA-L1"}, ensure_ascii=False)


def cudal1_prepare_task(args: dict[str, Any], settings: Settings) -> str:
    """Prepare a CUDA-L1 KernelBench task (ref + optimized scripts) for nsys profiling."""
    from spark_agent.cudal1_loader import get_entry, prepare_task, run_command_for

    work = _work_dir(settings)
    level_id = int(args.get("level_id", 1))
    task_id = int(args.get("task_id", 1))

    found = get_entry(work, level_id, task_id)
    if not found:
        return json.dumps({"error": f"task L{level_id}_T{task_id} not found in CUDA-L1 data"})
    entry, gpu = found

    task = prepare_task(work, entry, gpu)
    payload: dict[str, Any] = {
        "key": task.key,
        "level_id": task.level_id,
        "task_id": task.task_id,
        "score_default": task.score_default,
        "gpu_profile": task.gpu_profile,
        "ref_command": run_command_for(task, "ref"),
        "ref_script": task.ref_path,
    }
    if task.custom_path:
        payload["custom_command"] = run_command_for(task, "custom")
        payload["custom_script"] = task.custom_path
    return json.dumps(payload, ensure_ascii=False)


def nsys_compare_traces(args: dict[str, Any], settings: Settings) -> str:
    """Compare kernel summaries from two nsys traces (CUDA-L1 contrastive analysis)."""
    trace_a = str(args.get("trace_a", "")).strip()
    trace_b = str(args.get("trace_b", "")).strip()
    work = _work_dir(settings)

    def _resolve(name: str) -> str:
        if name.endswith(".nsys-rep"):
            return name
        return str(work / name / f"{name}.nsys-rep")

    path_a = _resolve(trace_a)
    path_b = _resolve(trace_b)

    result_a = json.loads(nsys_analyze({"report_path": path_a, "report": "cuda_gpu_kern_sum"}, settings))
    result_b = json.loads(nsys_analyze({"report_path": path_b, "report": "cuda_gpu_kern_sum"}, settings))

    def _top_kernels(stdout: str, n: int = 5) -> list[dict[str, str]]:
        kernels: list[dict[str, str]] = []
        for line in stdout.splitlines():
            if not line.strip() or line.startswith("-") or "Time (%)" in line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0].replace(".", "").isdigit():
                kernels.append(
                    {
                        "time_pct": parts[0],
                        "total_ns": parts[1] if len(parts) > 1 else "",
                        "name": " ".join(parts[6:]) if len(parts) > 6 else parts[-1],
                    }
                )
            if len(kernels) >= n:
                break
        return kernels

    return json.dumps(
        {
            "trace_a": trace_a,
            "trace_b": trace_b,
            "kernels_a": _top_kernels(str(result_a.get("stdout", ""))),
            "kernels_b": _top_kernels(str(result_b.get("stdout", ""))),
            "status_a": result_a.get("returncode"),
            "status_b": result_b.get("returncode"),
        },
        ensure_ascii=False,
    )


PROFILING_TOOLS: dict[str, Any] = {
    "nsys_profile": nsys_profile,
    "nsys_analyze": nsys_analyze,
    "nsys_list_traces": nsys_list_traces,
    "nsys_compare_traces": nsys_compare_traces,
    "cudal1_list_tasks": cudal1_list_tasks,
    "cudal1_prepare_task": cudal1_prepare_task,
    "write_cuda_script": write_cuda_script,
    "list_profiling_targets": list_profiling_targets,
}
