#!/usr/bin/env python3
"""Autonomous GPU profiling dataset generator for Qwythos fine-tuning.

Runs agent loops against sparkinfer (Qwythos-9B) with nsys/ncu profiling tools,
scores episodes for quality, and writes JSONL training data.

Designed for 24h unattended operation on a GPU server:
  SPARK_AGENT_BACKEND_URL=http://127.0.0.1:8080/v1 \\
  SPARK_AGENT_BACKEND_MODEL=qwythos-9b \\
  python3 scripts/prof_dataset_gen.py --hours 24

Output:
  {output_dir}/accepted.jsonl   — high-quality multi-tool profiling traces
  {output_dir}/rejected.jsonl  — low-quality episodes (for rejection sampling)
  {output_dir}/checkpoint.json — resume state
  {output_dir}/stats.jsonl     — per-episode metrics
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spark_agent.backend import SparkInferBackend  # noqa: E402
from spark_agent.config import Settings  # noqa: E402
from spark_agent.parser import ToolCall, format_assistant_tool_calls, parse_tool_calls  # noqa: E402
from spark_agent.prof_schemas import profiling_tool_schemas  # noqa: E402
from spark_agent.prompt import normalize_messages_for_backend  # noqa: E402
from spark_agent.tools import execute_tool  # noqa: E402

from prof_scenarios import SELF_GEN_PROMPT, pick_scenario  # noqa: E402

PROFILING_SYSTEM = """You are an expert GPU performance engineer with access to NVIDIA nsys (Nsight Systems) profiling tools.

Workflow:
1. For KernelBench workloads: cudal1_list_tasks → cudal1_prepare_task → nsys_profile (ref + custom)
2. For custom workloads: list_profiling_targets or write_cuda_script → nsys_profile
3. Analyze with nsys_analyze (cuda_gpu_kern_sum, cuda_gpu_mem_size_sum, cuda_api_sum)
4. Compare traces with nsys_compare_traces for contrastive analysis (CUDA-L1 style)
5. Deliver actionable recommendations grounded in measured data

CUDA-L1 context: deepreinforce-ai/CUDA-L1 provides 250 KernelBench kernel pairs (ref vs RL-optimized)
with ground-truth speedup scores. Use contrastive profiling to explain optimizations.

Rules:
- Never invent kernel names or timings — only report what tools returned
- Use nsys only (ncu is unavailable on this machine)
- Final answer must include: top kernels/metrics, bottleneck assessment, one concrete next step
"""

PROFILING_TOOL_NAMES = {
    "nsys_profile",
    "nsys_analyze",
    "nsys_list_traces",
    "nsys_compare_traces",
    "cudal1_list_tasks",
    "cudal1_prepare_task",
    "write_cuda_script",
    "list_profiling_targets",
    "python_executor",
    "web_search",
}


@dataclass
class EpisodeResult:
    scenario_id: str
    prompt: str
    messages: list[dict[str, Any]]
    rounds: int
    tools_used: list[str]
    tool_successes: int
    tool_failures: int
    final_answer: str
    duration_sec: float
    quality_score: float
    reward: dict[str, float]
    accepted: bool


@dataclass
class GeneratorState:
    episode_count: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    self_generated: list[dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    last_episode_at: str = ""


def _reconstruct_raw(reasoning: str, content: str) -> str:
    if reasoning.strip():
        return f"{reasoning.strip()}\n</think>\n\n{content}"
    return content


def _tool_succeeded(result: str) -> bool:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return "error" not in result.lower()
    if data.get("error"):
        return False
    if data.get("status") == "failed":
        return False
    if data.get("returncode", 0) != 0 and "stdout" not in data:
        return False
    return True


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+\.?\d*", text))


def score_episode(
    *,
    tools_used: list[str],
    tool_results: list[tuple[str, str]],
    final_answer: str,
    rounds: int,
    required_tools: set[str],
) -> tuple[float, dict[str, float]]:
    """Reward signal for reinforcement / filtering."""
    reward: dict[str, float] = {}

    profiling_tools = [t for t in tools_used if t in PROFILING_TOOL_NAMES and t not in ("python_executor", "web_search")]
    reward["profiling_tool_count"] = min(len(set(profiling_tools)) / 3.0, 1.0)

    successes = sum(1 for _, r in tool_results if _tool_succeeded(r))
    total = max(len(tool_results), 1)
    reward["tool_success_rate"] = successes / total

    required_hits = sum(1 for t in required_tools if t in tools_used)
    reward["required_tools"] = required_hits / max(len(required_tools), 1)

    reward["multi_round"] = min(rounds / 4.0, 1.0) if rounds >= 2 else 0.0

    all_tool_output = " ".join(r for _, r in tool_results)
    answer_nums = _extract_numbers(final_answer)
    tool_nums = _extract_numbers(all_tool_output)
    grounded = len(answer_nums & tool_nums) / max(len(answer_nums), 1) if answer_nums else 0.0
    reward["evidence_grounded"] = min(grounded, 1.0)

    actionable_keywords = ("recommend", "optimize", "bottleneck", "reduce", "increase", "try", "consider", "next step")
    reward["actionable"] = 1.0 if any(k in final_answer.lower() for k in actionable_keywords) else 0.3

    has_profile = "nsys_profile" in tools_used
    has_analyze = "nsys_analyze" in tools_used
    reward["profile_analyze_chain"] = 1.0 if (has_profile and has_analyze) else 0.0

    cudal1_tools = {"cudal1_list_tasks", "cudal1_prepare_task", "nsys_compare_traces"}
    reward["cudal1_contrastive"] = min(
        sum(1 for t in cudal1_tools if t in tools_used) / 2.0, 1.0
    )

    weights = {
        "profiling_tool_count": 0.12,
        "tool_success_rate": 0.18,
        "required_tools": 0.12,
        "multi_round": 0.08,
        "evidence_grounded": 0.18,
        "actionable": 0.08,
        "profile_analyze_chain": 0.12,
        "cudal1_contrastive": 0.12,
    }
    score = sum(reward[k] * weights[k] for k in weights)
    return score, reward


async def run_episode(
    backend: SparkInferBackend,
    settings: Settings,
    scenario: dict[str, Any],
    tool_schemas: list[dict],
) -> EpisodeResult:
    prompt = scenario["prompt"]
    scenario_id = scenario.get("id", "unknown")
    required_tools = set(scenario.get("required_tools", []))

    transcript: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    training_messages: list[dict[str, Any]] = [
        {"role": "system", "content": PROFILING_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    tools_used: list[str] = []
    tool_results: list[tuple[str, str]] = []
    started = time.perf_counter()
    final_answer = ""
    rounds = 0

    for _ in range(settings.prof_max_rounds):
        backend_messages = normalize_messages_for_backend(transcript, tool_schemas, PROFILING_SYSTEM)
        response = await backend.complete(
            backend_messages,
            max_tokens=settings.default_max_tokens,
            enable_thinking=settings.enable_thinking,
        )
        message = (response.get("choices") or [{}])[0].get("message", {})
        reasoning = str(message.get("reasoning_content", ""))
        content = str(message.get("content", ""))
        raw_text = _reconstruct_raw(reasoning, content)
        parsed = parse_tool_calls(content)
        rounds += 1

        training_messages.append({"role": "assistant", "content": raw_text})

        if not parsed.has_tool_call:
            final_answer = raw_text
            break

        assistant_msg = format_assistant_tool_calls(parsed.text_before, parsed.tool_calls)
        transcript.append({"role": "assistant", "content": assistant_msg})
        training_messages[-1] = {"role": "assistant", "content": assistant_msg}

        for call in parsed.tool_calls:
            tools_used.append(call.name)
            result = await asyncio.to_thread(
                execute_tool,
                call.name,
                call.arguments,
                settings,
                include_profiling=True,
            )
            tool_results.append((call.name, result))
            transcript.append({"role": "tool", "name": call.name, "content": result})
            training_messages.append({"role": "tool", "name": call.name, "content": result})

    elapsed = time.perf_counter() - started
    successes = sum(1 for _, r in tool_results if _tool_succeeded(r))
    failures = len(tool_results) - successes

    quality, reward = score_episode(
        tools_used=tools_used,
        tool_results=tool_results,
        final_answer=final_answer,
        rounds=rounds,
        required_tools=required_tools,
    )
    accepted = quality >= settings.prof_min_quality and successes > 0 and len(set(tools_used)) >= 2

    return EpisodeResult(
        scenario_id=scenario_id,
        prompt=prompt,
        messages=training_messages,
        rounds=rounds,
        tools_used=tools_used,
        tool_successes=successes,
        tool_failures=failures,
        final_answer=final_answer,
        duration_sec=elapsed,
        quality_score=quality,
        reward=reward,
        accepted=accepted,
    )


async def generate_scenario(
    backend: SparkInferBackend,
    settings: Settings,
    summary: str,
) -> dict[str, Any] | None:
    """Ask the model to propose a harder follow-up scenario."""
    prompt = SELF_GEN_PROMPT.format(summary=summary[:2000])
    messages = [{"role": "user", "content": prompt}]
    try:
        response = await backend.complete(messages, max_tokens=512, enable_thinking=False)
        content = str((response.get("choices") or [{}])[0].get("message", {}).get("content", ""))
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group())
        if "prompt" not in data or "id" not in data:
            return None
        data.setdefault("difficulty", 3)
        data.setdefault("required_tools", ["nsys_profile", "nsys_analyze"])
        data["source"] = "self_generated"
        return data
    except (json.JSONDecodeError, KeyError, IndexError):
        return None


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_state(path: Path) -> GeneratorState:
    if not path.exists():
        return GeneratorState(started_at=datetime.now(timezone.utc).isoformat())
    data = json.loads(path.read_text(encoding="utf-8"))
    return GeneratorState(
        episode_count=data.get("episode_count", 0),
        accepted_count=data.get("accepted_count", 0),
        rejected_count=data.get("rejected_count", 0),
        self_generated=data.get("self_generated", []),
        started_at=data.get("started_at", ""),
        last_episode_at=data.get("last_episode_at", ""),
    )


def _save_state(path: Path, state: GeneratorState) -> None:
    path.write_text(
        json.dumps(
            {
                "episode_count": state.episode_count,
                "accepted_count": state.accepted_count,
                "rejected_count": state.rejected_count,
                "self_generated": state.self_generated[-50:],
                "started_at": state.started_at,
                "last_episode_at": state.last_episode_at,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous GPU profiling dataset generator")
    parser.add_argument("--hours", type=float, default=24.0, help="Run duration (default: 24)")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--min-quality", type=float, default=None, help="Min quality threshold")
    parser.add_argument("--max-episodes", type=int, default=0, help="Stop after N episodes (0=unlimited)")
    args = parser.parse_args()

    settings = Settings()
    settings.sandbox_enabled = settings.prof_sandbox_enabled
    if args.min_quality is not None:
        settings.prof_min_quality = args.min_quality

    output_dir = Path(args.output_dir or os.environ.get("PROF_DATASET_DIR", settings.prof_workdir))
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SPARK_AGENT_PROF_WORKDIR", str(output_dir / "traces"))

    accepted_path = output_dir / "accepted.jsonl"
    rejected_path = output_dir / "rejected.jsonl"
    stats_path = output_dir / "stats.jsonl"
    checkpoint_path = output_dir / "checkpoint.json"

    state = _load_state(checkpoint_path)
    if not state.started_at:
        state.started_at = datetime.now(timezone.utc).isoformat()

    rng = random.Random(args.seed + state.episode_count)
    backend = SparkInferBackend(settings)
    tool_schemas = profiling_tool_schemas()

    if not await backend.health():
        print(f"[prof_dataset_gen] ERROR: backend unhealthy at {settings.backend_url}", file=sys.stderr)
        sys.exit(1)

    deadline = time.time() + args.hours * 3600
    print(
        f"[prof_dataset_gen] starting: {args.hours}h, output={output_dir}, "
        f"backend={settings.backend_url}, model={settings.backend_model}",
        file=sys.stderr,
    )

    while time.time() < deadline:
        if args.max_episodes and state.episode_count >= args.max_episodes:
            break

        scenario = pick_scenario(
            episode_count=state.episode_count,
            self_generated=state.self_generated,
            rng=rng,
        )
        print(
            f"[prof_dataset_gen] episode {state.episode_count + 1}: {scenario['id']} "
            f"(diff={scenario.get('difficulty', '?')})",
            file=sys.stderr,
        )

        try:
            episode = await run_episode(backend, settings, scenario, tool_schemas)
        except Exception as exc:
            print(f"[prof_dataset_gen] episode failed: {exc}", file=sys.stderr)
            _append_jsonl(
                stats_path,
                {
                    "episode": state.episode_count,
                    "scenario_id": scenario["id"],
                    "error": str(exc),
                    "ts": datetime.now(timezone.utc).isoformat(),
                },
            )
            await asyncio.sleep(5)
            continue

        record = {
            "id": str(uuid.uuid4()),
            "messages": episode.messages,
            "metadata": {
                "scenario_id": episode.scenario_id,
                "scenario_source": scenario.get("source", "seed"),
                "prompt": episode.prompt,
                "quality_score": round(episode.quality_score, 4),
                "reward": {k: round(v, 4) for k, v in episode.reward.items()},
                "tools_used": episode.tools_used,
                "rounds": episode.rounds,
                "duration_sec": round(episode.duration_sec, 2),
                "tool_successes": episode.tool_successes,
                "tool_failures": episode.tool_failures,
                "ts": datetime.now(timezone.utc).isoformat(),
            },
        }

        if episode.accepted:
            _append_jsonl(accepted_path, record)
            state.accepted_count += 1
            print(
                f"[prof_dataset_gen] ACCEPTED q={episode.quality_score:.2f} "
                f"tools={set(episode.tools_used)} rounds={episode.rounds}",
                file=sys.stderr,
            )
            if state.accepted_count % 3 == 0:
                summary = (
                    f"Scenario: {episode.scenario_id}\n"
                    f"Tools: {episode.tools_used}\n"
                    f"Quality: {episode.quality_score:.2f}\n"
                    f"Answer excerpt: {episode.final_answer[:500]}"
                )
                new_scenario = await generate_scenario(backend, settings, summary)
                if new_scenario:
                    state.self_generated.append(new_scenario)
                    print(
                        f"[prof_dataset_gen] self-generated scenario: {new_scenario['id']}",
                        file=sys.stderr,
                    )
        else:
            _append_jsonl(rejected_path, record)
            state.rejected_count += 1
            print(
                f"[prof_dataset_gen] rejected q={episode.quality_score:.2f} "
                f"tools={set(episode.tools_used)}",
                file=sys.stderr,
            )

        _append_jsonl(
            stats_path,
            {
                "episode": state.episode_count,
                **record["metadata"],
                "accepted": episode.accepted,
            },
        )

        state.episode_count += 1
        state.last_episode_at = datetime.now(timezone.utc).isoformat()
        _save_state(checkpoint_path, state)

        remaining = deadline - time.time()
        print(
            f"[prof_dataset_gen] progress: {state.accepted_count} accepted, "
            f"{state.rejected_count} rejected, {remaining / 3600:.1f}h remaining",
            file=sys.stderr,
        )

        await asyncio.sleep(2)

    print(
        f"[prof_dataset_gen] done: {state.accepted_count} accepted, "
        f"{state.rejected_count} rejected → {output_dir}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    asyncio.run(main())
