"""Tool schemas for GPU profiling (nsys-only) dataset generation."""

from __future__ import annotations

from typing import Any

PROFILING_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "cudal1_list_tasks",
            "description": (
                "List CUDA-L1 KernelBench tasks: reference vs RL-optimized CUDA kernel pairs "
                "with ground-truth speedup scores (deepreinforce-ai/CUDA-L1). "
                "Use for contrastive nsys profiling scenarios."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "description": "KernelBench level (1=simple, 2=medium, 3=hard)",
                    },
                    "min_speedup": {
                        "type": "number",
                        "description": "Minimum reported speedup (default 1.2)",
                        "default": 1.2,
                    },
                    "limit": {"type": "integer", "description": "Max tasks to return", "default": 15},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cudal1_prepare_task",
            "description": (
                "Prepare a CUDA-L1 task: writes ref.py and custom.py scripts, "
                "returns shell commands for nsys_profile on baseline vs optimized kernels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "level_id": {"type": "integer", "description": "KernelBench level (1-3)"},
                    "task_id": {"type": "integer", "description": "Task index within level"},
                },
                "required": ["level_id", "task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_profiling_targets",
            "description": (
                "List available GPU workloads (CUDA-L1 KernelBench, PyTorch benchmarks, "
                "previously generated scripts)."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_cuda_script",
            "description": (
                "Write a Python GPU benchmark script to disk for profiling. "
                "Script can be profiled with nsys_profile."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete Python source code"},
                    "script_name": {
                        "type": "string",
                        "description": "Optional filename (default: auto-generated)",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nsys_profile",
            "description": (
                "Profile a shell command with NVIDIA Nsight Systems (nsys). "
                "Captures GPU kernel timeline, CUDA API calls, memory transfers. "
                "Returns path to .nsys-rep report for nsys_analyze."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to profile (e.g. python3 /path/to/bench.py)",
                    },
                    "trace_name": {
                        "type": "string",
                        "description": "Short identifier for this trace (alphanumeric)",
                    },
                    "duration_limit_sec": {
                        "type": "integer",
                        "description": "Max capture duration in seconds (5-180)",
                        "default": 30,
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nsys_analyze",
            "description": (
                "Extract statistics from an nsys report. Reports: cuda_gpu_kern_sum (kernel time), "
                "cuda_gpu_mem_size_sum (memory), cuda_api_sum (API overhead), nvtx_sum, osrt_sum."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "report_path": {"type": "string", "description": "Path to .nsys-rep file"},
                    "trace_name": {
                        "type": "string",
                        "description": "Alternative: trace name from nsys_profile",
                    },
                    "report": {
                        "type": "string",
                        "description": "Report type (default: cuda_gpu_kern_sum)",
                        "default": "cuda_gpu_kern_sum",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nsys_compare_traces",
            "description": (
                "Compare kernel summaries from two nsys traces. "
                "Essential for CUDA-L1 contrastive analysis (baseline vs optimized)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "trace_a": {
                        "type": "string",
                        "description": "First trace name or .nsys-rep path (baseline)",
                    },
                    "trace_b": {
                        "type": "string",
                        "description": "Second trace name or .nsys-rep path (optimized)",
                    },
                },
                "required": ["trace_a", "trace_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "nsys_list_traces",
            "description": "List previously captured nsys traces in the work directory.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_executor",
            "description": (
                "Execute Python 3 in a sandbox. Use for parsing profiler output or quick verification."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code to run"},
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
                "Search for NVIDIA nsys documentation, CUDA-L1, KernelBench, or optimization guides."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {
                        "type": "integer",
                        "description": "Max results (1-10)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def profiling_tool_schemas() -> list[dict[str, Any]]:
    return list(PROFILING_TOOL_SCHEMAS)
