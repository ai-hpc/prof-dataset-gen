"""Seed scenarios for GPU profiling tool-use dataset generation."""

from __future__ import annotations

import random
from typing import Any

# CUDA-L1 contrastive scenarios (high value for RL/SFT on tool-calling profilers)
CUDAL1_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "cudal1_contrastive_profile",
        "difficulty": 2,
        "source": "cuda-l1",
        "prompt": (
            "Use cudal1_list_tasks to pick a KernelBench task with speedup > 1.5x. "
            "Prepare it with cudal1_prepare_task, then profile BOTH the reference (ref) "
            "and optimized (custom) versions with nsys_profile (separate traces). "
            "Analyze each with nsys_analyze (cuda_gpu_kern_sum), compare with nsys_compare_traces, "
            "and explain which kernels changed and why the optimized version is faster. "
            "Cite the CUDA-L1 reported speedup score."
        ),
        "required_tools": {"cudal1_list_tasks", "cudal1_prepare_task", "nsys_profile", "nsys_analyze", "nsys_compare_traces"},
    },
    {
        "id": "cudal1_kernel_bottleneck",
        "difficulty": 3,
        "source": "cuda-l1",
        "prompt": (
            "Pick a CUDA-L1 level-1 task, profile only the reference kernel with nsys, "
            "identify the dominant kernel by time %, then profile the optimized version "
            "and quantify how much that kernel's share decreased. "
            "Recommend what optimization technique CUDA-L1 likely applied."
        ),
        "required_tools": {"cudal1_prepare_task", "nsys_profile", "nsys_analyze"},
    },
    {
        "id": "cudal1_memory_vs_compute",
        "difficulty": 3,
        "source": "cuda-l1",
        "prompt": (
            "Select a CUDA-L1 task from level 2, profile ref and custom versions. "
            "Use nsys_analyze with cuda_gpu_kern_sum AND cuda_gpu_mem_size_sum on both traces. "
            "Determine if the speedup comes from fewer memory transfers, different kernels, "
            "or shorter kernel durations. Ground your answer in the stats."
        ),
        "required_tools": {"cudal1_list_tasks", "nsys_profile", "nsys_analyze"},
    },
    {
        "id": "cudal1_api_overhead",
        "difficulty": 3,
        "source": "cuda-l1",
        "prompt": (
            "Profile a CUDA-L1 optimized kernel and analyze cuda_api_sum report. "
            "Compare API overhead patterns vs a simple PyTorch matmul. "
            "Does the CUDA-L1 kernel reduce launch overhead? Cite specific API call times."
        ),
        "required_tools": {"cudal1_prepare_task", "nsys_profile", "nsys_analyze"},
    },
    {
        "id": "cudal1_level3_hard",
        "difficulty": 4,
        "source": "cuda-l1",
        "prompt": (
            "Find a CUDA-L1 level-3 task with speedup > 2x. Profile ref vs custom, "
            "compare traces, and write a concise optimization postmortem: "
            "what was slow, what changed, measured speedup vs CUDA-L1 ground truth."
        ),
        "required_tools": {"cudal1_list_tasks", "cudal1_prepare_task", "nsys_profile", "nsys_compare_traces"},
    },
]

SEED_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "matmul_baseline",
        "difficulty": 1,
        "prompt": (
            "Profile a 4096×4096 PyTorch matrix multiply on GPU using nsys. "
            "Identify the top 3 kernels by time percentage and report their names and timings. "
            "Use list_profiling_targets to find a workload, nsys_profile to capture, "
            "and nsys_analyze with cuda_gpu_kern_sum to extract stats."
        ),
        "required_tools": {"nsys_profile", "nsys_analyze"},
    },
    {
        "id": "memory_transfer_audit",
        "difficulty": 2,
        "prompt": (
            "Write a PyTorch script that does a large host-to-device copy followed by a kernel, "
            "profile it with nsys, and use cuda_gpu_mem_size_sum report to quantify memcpy overhead. "
            "Recommend whether the memcpy is a bottleneck."
        ),
        "required_tools": {"write_cuda_script", "nsys_profile", "nsys_analyze"},
    },
    {
        "id": "cuda_api_overhead",
        "difficulty": 2,
        "prompt": (
            "Profile a PyTorch workload and use nsys_analyze with cuda_api_sum report. "
            "Identify the top CUDA API calls by time. Explain if API launch overhead "
            "is significant relative to kernel execution."
        ),
        "required_tools": {"nsys_profile", "nsys_analyze"},
    },
    {
        "id": "compare_traces",
        "difficulty": 3,
        "prompt": (
            "Profile the same matmul workload twice: once with 1024×1024 matrices, "
            "once with 8192×8192. Compare kernel summaries with nsys_compare_traces and explain "
            "how kernel time scaling differs from naive O(n³) expectation."
        ),
        "required_tools": {"nsys_profile", "nsys_analyze", "nsys_compare_traces"},
    },
    {
        "id": "attention_pattern",
        "difficulty": 3,
        "prompt": (
            "Write a PyTorch script simulating a small attention block "
            "(Q @ K.T softmax @ V with seq_len=512, hidden=64), profile with nsys, "
            "and identify which kernel dominates. Suggest one optimization based on the data."
        ),
        "required_tools": {"write_cuda_script", "nsys_profile", "nsys_analyze"},
    },
]

SELF_GEN_PROMPT = """You are designing training scenarios for a GPU profiling AI agent using nsys (Nsight Systems).

Given this successful profiling episode summary:
{summary}

Generate ONE new, harder profiling task that:
1. Requires multi-step nsys tool use (nsys_profile, nsys_analyze, nsys_compare_traces, cudal1_prepare_task)
2. Builds on insights from the summary (CUDA-L1 contrastive comparison, kernel diff, optimization follow-up)
3. Has a concrete, verifiable deliverable (specific metrics, kernel names, recommendations)
4. Is realistic for an RTX 5090 with PyTorch CUDA and CUDA-L1 KernelBench workloads

Reply with ONLY a JSON object (no markdown):
{{"id": "short_snake_case_id", "difficulty": N, "prompt": "the task prompt", "required_tools": ["tool1", "tool2"]}}
"""


def pick_scenario(
    *,
    episode_count: int,
    self_generated: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    """Select next scenario: CUDA-L1 weighted after warmup, increasing difficulty."""
    pool: list[dict[str, Any]] = []
    max_diff = min(4, 1 + episode_count // 4)

    # After episode 2, heavily weight CUDA-L1 scenarios (high-value contrastive data)
    if episode_count >= 2:
        for s in CUDAL1_SCENARIOS:
            if s["difficulty"] <= max_diff:
                pool.extend([s] * 3)  # 3x weight

    for s in SEED_SCENARIOS:
        if s["difficulty"] <= max_diff:
            pool.append(s)

    for s in self_generated[-20:]:
        if s.get("difficulty", 2) <= max_diff + 1:
            pool.append(s)

    if not pool:
        pool = list(CUDAL1_SCENARIOS) + list(SEED_SCENARIOS)

    return rng.choice(pool)
