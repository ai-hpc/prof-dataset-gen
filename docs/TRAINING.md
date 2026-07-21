# Training Qwythos-9B on cuda-nsys-training (Axolotl)

Fine-tune [empero-ai/Qwythos-9B-Claude-Mythos-5-1M](https://huggingface.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M)
on [gittensor-model-hub/cuda-nsys-training](https://huggingface.co/datasets/gittensor-model-hub/cuda-nsys-training)
using **Axolotl** (QLoRA SFT → optional DPO) on a single **RTX 5090 (32GB)**.

## Why this works

| Piece | Detail |
|-------|--------|
| Base | Qwythos-9B = full SFT of Qwen3.5-9B (Apache-2.0), native `<tool_call>` XML |
| Dataset | ~5.8k accepted multi-turn nsys / CUDA-L1 agent trajectories |
| Goal | Specialize tool chaining: `cudal1_*` → `nsys_profile` → `nsys_analyze` / `nsys_compare_traces` |
| Method | Assistant-only loss (same idea as Empero’s original SFT) via Axolotl `roles_to_train: [assistant]` |

**Important:** Axolotl trains **HF safetensors**, not GGUF. After training, merge LoRA and re-quantize for sparkinfer.

## Pipeline

```text
HF dataset  →  prep (tool→user)  →  Axolotl QLoRA SFT  →  [optional DPO]  →  merge  →  GGUF  →  sparkinfer
```

```mermaid
flowchart LR
  DS["cuda-nsys-training<br/>HF dataset"] --> PREP["prep_axolotl_sft.py<br/>tool→user + filter"]
  PREP --> SFT["Axolotl QLoRA SFT<br/>sft_axolotl.yml"]
  SFT --> DPO["optional DPO<br/>dpo_axolotl.yml"]
  DPO --> MERGE["merge LoRA"]
  MERGE --> GGUF["llama.cpp quant"]
  GGUF --> SI["sparkinfer :8080"]
```

## Hardware (RTX 5090)

| Resource | Requirement |
|----------|-------------|
| VRAM | Stop sparkinfer first (~15GB was in use). QLoRA 9B @ 4k needs ~12–20GB |
| Disk | ≥80GB free (model ~18GB bf16 shards + cache + checkpoints) |
| RAM | ≥48GB recommended |

```bash
# free GPU before training
pkill -f sparkinfer_server || true
nvidia-smi
```

## 1. Install Axolotl

```bash
cd /workspace
git clone https://github.com/ai-hpc/prof-dataset-gen.git
cd prof-dataset-gen

python3 -m venv .venv-train
source .venv-train/bin/activate
pip install -U pip wheel
# Pin to a recent Axolotl release that supports Qwen3 chat templates
pip install "axolotl[flash-attn]>=0.9.0"
# Qwen3.5 multimodal / hybrid attention may need:
pip install -U "transformers>=4.57.0" accelerate peft datasets bitsandbytes
```

If flash-attn build fails on Blackwell, install without it and set `flash_attention: false` in the YAML.

## 2. Prepare data

```bash
python scripts/prep_axolotl_sft.py \
  --dataset gittensor-model-hub/cuda-nsys-training \
  --out-dir data/axolotl \
  --min-quality 0.75

python scripts/prep_axolotl_dpo.py \
  --dataset gittensor-model-hub/cuda-nsys-training \
  --out-dir data/axolotl \
  --min-chosen-quality 0.80
```

Outputs:

| File | Use |
|------|-----|
| `data/axolotl/sft_train.jsonl` | SFT train |
| `data/axolotl/sft_eval.jsonl` | SFT eval |
| `data/axolotl/dpo_pairs.jsonl` | DPO (prompt + chosen/rejected final turns) |

Prep maps `role: tool` → `role: user` wrapped in `<tool_response>...</tool_response>` so Axolotl chat templates match spark-agent inference.

## 3. SFT (QLoRA)

```bash
# edit base_model path / HF cache if needed
axolotl train configs/sft_axolotl.yml
# or:
bash scripts/run_sft_5090.sh
```

Defaults (see `configs/sft_axolotl.yml`):

- **base_model:** `empero-ai/Qwythos-9B-Claude-Mythos-5-1M`
- **adapter:** QLoRA 4-bit, r=64, α=128
- **seq:** 4096 (raise to 8192 if VRAM allows)
- **epochs:** 2
- **lr:** 1e-4 cosine
- **train:** assistant turns only

Checkpoints → `outputs/sft-qwythos-nsys/`

### Multimodal / Qwen3.5 caveats

Qwythos is a **multimodal** Qwen3.5 checkpoint (`AutoModelForImageTextToText`). Axolotl expects a causal LM path.

If Axolotl fails to load the model:

1. Set `trust_remote_code: true` (already in YAML)
2. Ensure recent `transformers` with Qwen3.5 support
3. Fallback: `scripts/train_trl_sft.py` (TRL SFTTrainer, text-only) — Empero’s original stack used TRL

## 4. Optional DPO

After SFT:

```bash
# point base_model / adapter at SFT output in configs/dpo_axolotl.yml
axolotl train configs/dpo_axolotl.yml
```

DPO uses same-scenario pairs: high-quality accepted final answer vs rejected / low-quality answer.

## 5. Merge + GGUF for sparkinfer

```bash
# merge LoRA into base (Axolotl merge or peft)
axolotl merge-lora configs/sft_axolotl.yml --lora-model-dir outputs/sft-qwythos-nsys

# quantize with llama.cpp or your usual GGUF pipeline
# then restart sparkinfer pointing at the new GGUF
```

## 6. Eval after train

Reuse spark-agent harness + a holdout of `sft_eval.jsonl`:

```bash
# qualitative: run 20 eval prompts through sparkinfer + nsys tools
# metric: tool_success_rate, profile→analyze chain, evidence_grounded
```

## Sampling (inference)

Keep Empero’s recommended settings:

```text
temperature=0.6  top_p=0.95  top_k=20  repetition_penalty=1.05
```

## File map

| Path | Role |
|------|------|
| `docs/TRAINING.md` | This guide |
| `configs/sft_axolotl.yml` | QLoRA SFT |
| `configs/dpo_axolotl.yml` | DPO |
| `scripts/prep_axolotl_sft.py` | Dataset → SFT JSONL |
| `scripts/prep_axolotl_dpo.py` | Dataset → DPO pairs |
| `scripts/run_sft_5090.sh` | One-shot remote launcher |
| `scripts/train_trl_sft.py` | TRL fallback if Axolotl can’t load multimodal |

## References

- Model: https://huggingface.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M
- Dataset: https://huggingface.co/datasets/gittensor-model-hub/cuda-nsys-training
- Axolotl chat templates: https://docs.axolotl.ai/docs/dataset-formats/conversation.html
- Axolotl DPO: https://docs.axolotl.ai/docs/rlhf.html
