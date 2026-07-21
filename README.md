# prof-dataset-gen

Autonomous **nsys (Nsight Systems) profiling dataset generator** for fine-tuning Qwythos-9B on GPU tool-calling — especially **contrastive CUDA-L1 / KernelBench** workloads.

Qwythos drives its own training data: it picks profiling scenarios, runs real `nsys` tools on real GPU kernels, gets scored on evidence grounding, and bootstraps harder scenarios from successful runs.

```
Remote RTX 5090
├── sparkinfer_server :8080     ← Qwythos-9B inference
├── prof_dataset_gen.py         ← 24h autonomous loop
├── nsys                          ← GPU timeline profiling
├── CUDA-L1 KernelBench pairs     ← ref vs optimized kernels
└── output/accepted.jsonl         ← SFT / RL training data
```

## Quick start

### 1. Prerequisites

- NVIDIA GPU with CUDA + **nsys** (Nsight Systems)
- **sparkinfer-server** running Qwythos-9B on port 8080
- Python 3.10+

### 2. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Run 24h generator

```bash
export SPARK_AGENT_BACKEND_URL=http://127.0.0.1:8080/v1
export SPARK_AGENT_BACKEND_MODEL=qwythos-9b
export SPARK_AGENT_SANDBOX_ENABLED=0
export SPARK_AGENT_PROF_WORKDIR=/tmp/prof-traces
export CUDA_L1_GPU_PROFILE=h100   # closest to RTX 5090

python3 scripts/prof_dataset_gen.py --hours 24 --output-dir ./output
```

### 4. Deploy to remote GPU box

```bash
REMOTE_HOST=root@YOUR_GPU_IP REMOTE_PORT=22 ./scripts/deploy_prof_dataset.sh
```

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full diagrams and component details.

```mermaid
flowchart TB
    subgraph Remote["GPU Server"]
        SI["sparkinfer_server<br/>Qwythos-9B :8080"]
        GEN["prof_dataset_gen.py"]
        TOOLS["nsys + CUDA-L1 tools"]
        OUT["accepted.jsonl"]
        GEN <-->|chat| SI
        GEN --> TOOLS
        GEN --> OUT
    end
```

## Tools (nsys-only)

| Tool | Purpose |
|------|---------|
| `cudal1_list_tasks` | Browse KernelBench tasks with ground-truth speedups |
| `cudal1_prepare_task` | Write ref/custom scripts, return run commands |
| `nsys_profile` | Capture GPU timeline trace |
| `nsys_analyze` | Extract kernel / memory / API stats |
| `nsys_compare_traces` | Contrastive diff (baseline vs optimized) |
| `write_cuda_script` | Create custom PyTorch CUDA benchmarks |
| `list_profiling_targets` | Discover available workloads |

## Output format

Each line in `accepted.jsonl`:

```json
{
  "id": "uuid",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "Profile CUDA-L1 task..."},
    {"role": "assistant", "content": "<tool_call>...</tool_call>"},
    {"role": "tool", "name": "nsys_profile", "content": "{...}"}
  ],
  "metadata": {
    "scenario_id": "cudal1_contrastive_profile",
    "quality_score": 0.84,
    "reward": {"tool_success_rate": 1.0, "cudal1_contrastive": 0.67},
    "tools_used": ["cudal1_prepare_task", "nsys_profile", "nsys_analyze"]
  }
}
```

Compatible with Qwythos SFT format (XML `<tool_call>` blocks).

## Quality scoring

Episodes are accepted when `quality_score >= 0.55` based on:

- Tool success rate
- Profile → analyze chain
- Evidence grounding (numbers in answer match tool output)
- CUDA-L1 contrastive bonus (`cudal1_*` + `nsys_compare_traces`)
- Actionable recommendations in final answer

Rejected episodes go to `rejected.jsonl` for rejection sampling.

## CUDA-L1 integration

Uses [deepreinforce-ai/CUDA-L1](https://github.com/deepreinforce-ai/CUDA-L1) KernelBench pairs:

- 250 PyTorch GPU workloads (levels 1–3)
- `ref_code` vs `custom_code` with reported speedup scores
- Ideal for contrastive nsys profiling training

Data is downloaded on first use from `optimized_cuda_code/{h100,a100,l40,...}.json`.

## Self-bootstrapping

Every 3 accepted episodes, Qwythos generates a harder follow-up scenario and adds it to the pool — curriculum increases automatically over 24h.

## Monitor

```bash
tail -f logs/generator.log
wc -l output/accepted.jsonl
cat output/checkpoint.json
```

## Related projects

- [spark-agent](https://github.com/gittensor-ai-lab/spark-agent) — tool gateway (upstream)
- [CUDA-L1](https://github.com/deepreinforce-ai/CUDA-L1) — contrastive RL CUDA optimization
- [KernelBench](https://github.com/ScalingIntelligence/KernelBench) — 250 GPU kernel workloads
- [nsys-ai](https://github.com/GindaChen/nsys-ai) — AI analysis for nsys profiles

## Fine-tune Qwythos (Axolotl / RTX 5090)

Full guide: **[docs/TRAINING.md](docs/TRAINING.md)**

```bash
# on GPU node
bash scripts/run_sft_5090.sh
# Axolotl QLoRA → outputs/sft-qwythos-nsys/
# optional DPO: axolotl train configs/dpo_axolotl.yml
```

| Config | Purpose |
|--------|---------|
| `configs/sft_axolotl.yml` | QLoRA SFT on `empero-ai/Qwythos-9B-Claude-Mythos-5-1M` |
| `configs/dpo_axolotl.yml` | DPO on accepted vs rejected pairs |
| Dataset | [gittensor-model-hub/cuda-nsys-training](https://huggingface.co/datasets/gittensor-model-hub/cuda-nsys-training) |

## License

MIT
