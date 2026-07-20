# Architecture

Autonomous nsys profiling dataset generator — system design and data flow.

## System overview

```mermaid
flowchart TB
    subgraph Remote["RTX 5090 Server"]
        direction TB

        subgraph Inference["Inference Layer"]
            SI["sparkinfer_server<br/>Qwythos-9B :8080"]
            API["/v1/chat/completions<br/>/health /v1/models"]
            SI --> API
        end

        subgraph Generator["24h Dataset Generator"]
            GEN["prof_dataset_gen.py<br/>autonomous loop"]
            CKPT["checkpoint.json<br/>resume state"]
            SCEN["prof_scenarios.py<br/>seeds + self-generated"]
            GEN --> CKPT
            SCEN --> GEN
        end

        subgraph Agent["spark-agent Tool Runtime"]
            LOOP["Agent loop<br/>parse XML tool calls"]
            TOOLS["Profiling tools"]
            NSYS["nsys_profile<br/>nsys_analyze<br/>nsys_compare_traces"]
            CUDAL1["cudal1_list_tasks<br/>cudal1_prepare_task"]
            OTHER["write_cuda_script<br/>list_profiling_targets<br/>python_executor / web_search"]
            TOOLS --> NSYS
            TOOLS --> CUDAL1
            TOOLS --> OTHER
        end

        subgraph Workloads["GPU Workloads"]
            KB["CUDA-L1 / KernelBench<br/>ref.py vs custom.py"]
            PT["PyTorch CUDA benches<br/>matmul, attention, conv2d"]
            TRACES["nsys traces<br/>.nsys-rep / .sqlite"]
            KB --> TRACES
            PT --> TRACES
        end

        subgraph Output["Training Dataset Output"]
            ACC["accepted.jsonl<br/>high-quality episodes"]
            REJ["rejected.jsonl<br/>low-quality episodes"]
            STATS["stats.jsonl<br/>per-episode metrics"]
        end

        GEN --> LOOP
        LOOP <-->|"HTTP chat"| API
        LOOP --> TOOLS
        NSYS --> TRACES
        CUDAL1 --> KB
        LOOP -->|"score + filter"| ACC
        LOOP --> REJ
        LOOP --> STATS
    end
```

## Episode sequence

```mermaid
sequenceDiagram
    participant G as prof_dataset_gen
    participant Q as Qwythos-9B (sparkinfer)
    participant T as spark-agent tools
    participant N as nsys
    participant C as CUDA-L1 workloads
    participant D as accepted.jsonl

    G->>G: Load checkpoint
    G->>G: Pick scenario (seed or self-generated)

    loop Up to 10 tool rounds
        G->>Q: User prompt + tool schemas
        Q-->>G: Reasoning + tool_call XML

        alt CUDA-L1 contrastive task
            G->>T: cudal1_list_tasks
            T-->>G: KernelBench tasks + speedups
            G->>T: cudal1_prepare_task
            T->>C: Write ref.py / custom.py
            T-->>G: run commands
            G->>T: nsys_profile (ref)
            T->>N: Profile baseline
            N-->>T: trace A
            G->>T: nsys_profile (custom)
            T->>N: Profile optimized
            N-->>T: trace B
            G->>T: nsys_analyze + nsys_compare_traces
            T-->>G: kernel stats + diff
        else Generic profiling
            G->>T: nsys_profile / write_cuda_script
            T->>N: Capture trace
            N-->>T: kernel summary
        end

        G->>Q: Tool results as tool_response
    end

    Q-->>G: Final answer (metrics + recommendation)
    G->>G: Score episode
    alt quality >= 0.55
        G->>D: Append accepted.jsonl
        G->>Q: Generate harder scenario
        G->>G: Add to self_generated pool
    else low quality
        G->>G: Append rejected.jsonl
    end
    G->>G: Update checkpoint.json
```

## One episode flow

```mermaid
flowchart LR
    E1["1. Pick scenario"] --> E2["2. Qwythos plans"]
    E2 --> E3["3. Tool calls"]
    E3 --> E4["4. nsys capture"]
    E4 --> E5["5. Analyze + compare"]
    E5 --> E6["6. Final answer"]
    E6 --> E7["7. Quality score"]
    E7 --> E8["8. Save JSONL"]
    E8 --> E9["9. Self-generate<br/>new scenario"]
```

## Training record shape

```mermaid
flowchart LR
    subgraph Record["accepted.jsonl row"]
        MSG["messages[]<br/>system → user → assistant+tools → tool results → final"]
        META["metadata<br/>quality_score, reward, tools_used, scenario_id"]
    end

    MSG --> FT["Fine-tune Qwythos<br/>on tool-calling"]
    META --> RL["RL reward signal<br/>for reinforcement training"]
```

## Component map

| Layer | File | Role |
|-------|------|------|
| Orchestrator | `scripts/prof_dataset_gen.py` | 24h loop, scoring, checkpointing |
| Scenarios | `scripts/prof_scenarios.py` | Seed + CUDA-L1 scenarios, self-gen prompt |
| CUDA-L1 loader | `spark_agent/cudal1_loader.py` | Download KernelBench pairs, write scripts |
| Profiling tools | `spark_agent/profiling_tools.py` | nsys subprocess wrappers |
| Tool schemas | `spark_agent/prof_schemas.py` | Qwythos XML tool definitions |
| Backend client | `spark_agent/backend.py` | HTTP client to sparkinfer |
| Parser | `spark_agent/parser.py` | Parse `<tool_call>` XML |
| Deploy | `scripts/deploy_prof_dataset.sh` | rsync + remote setup |

## Reward weights

| Signal | Weight | Description |
|--------|--------|-------------|
| `profiling_tool_count` | 0.12 | Diversity of profiling tools used |
| `tool_success_rate` | 0.18 | Fraction of successful tool calls |
| `required_tools` | 0.12 | Scenario-required tools invoked |
| `multi_round` | 0.08 | Multi-step reasoning (≥2 rounds) |
| `evidence_grounded` | 0.18 | Answer numbers match tool output |
| `actionable` | 0.08 | Contains optimization recommendation |
| `profile_analyze_chain` | 0.12 | Both nsys_profile and nsys_analyze used |
| `cudal1_contrastive` | 0.12 | CUDA-L1 + compare traces bonus |

## Directory layout (runtime)

```
/workspace/prof-dataset-gen/
├── spark_agent/           # Tool runtime
├── scripts/
│   ├── prof_dataset_gen.py
│   ├── prof_scenarios.py
│   └── deploy_prof_dataset.sh
├── output/
│   ├── accepted.jsonl     # Training data
│   ├── rejected.jsonl
│   ├── stats.jsonl
│   └── checkpoint.json    # Resume state
├── traces/
│   ├── cudal1/L1_T1/      # ref.py, custom.py, _runner.py
│   └── *.nsys-rep
└── logs/
    └── generator.log
```

## Design decisions

### nsys-only (no ncu)

Nsight Compute (`ncu`) requires GPU performance counter permissions (`ERR_NVGPUCTRPERM`) on many cloud GPUs. nsys timeline profiling works everywhere and still provides kernel names, timings, memory transfers, and API overhead — sufficient for contrastive CUDA-L1 training.

### Direct tools, not MCP

Tools are implemented as Python functions called via Qwythos XML `<tool_call>` format (same as sparkinfer-web), not a separate MCP transport. Inspired by:

- [korovkoalexander/nsys_profiler_mcp](https://github.com/korovkoalexander/nsys_profiler_mcp)
- [onlyxItachi/PerfDigest-MCP](https://github.com/onlyxItachi/PerfDigest-MCP)
- [GindaChen/nsys-ai](https://github.com/GindaChen/nsys-ai)

### CUDA-L1 contrastive pairs

[deepreinforce-ai/CUDA-L1](https://github.com/deepreinforce-ai/CUDA-L1) provides ref vs RL-optimized kernel pairs with ground-truth speedup — ideal for training agents that must:

1. Profile baseline with nsys
2. Profile optimized version
3. Compare traces
4. Explain speedup with real kernel names and metrics

## Resume after API outage

The generator reads `checkpoint.json` on start. If sparkinfer goes down:

```bash
# Restart sparkinfer
nohup sparkinfer_server --model ... --port 8080 &

# Resume generator (picks up from last episode)
python3 scripts/prof_dataset_gen.py --hours 24 --output-dir ./output
```

Episode count and accepted/rejected tallies are preserved.
