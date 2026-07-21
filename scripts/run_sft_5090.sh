#!/usr/bin/env bash
# One-shot QLoRA SFT on RTX 5090 for Qwythos + cuda-nsys-training
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$HF_HOME" data/axolotl outputs logs

echo "==> Freeing GPU (stop sparkinfer if running)"
pkill -f sparkinfer_server 2>/dev/null || true
sleep 2
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true

if [[ ! -d .venv-train ]]; then
  python3 -m venv .venv-train
fi
# shellcheck disable=SC1091
source .venv-train/bin/activate
pip install -U pip wheel setuptools
pip install -q "datasets>=2.19" "huggingface_hub>=0.24" accelerate peft bitsandbytes
# Axolotl — may take a few minutes
pip install -q "axolotl>=0.9.0" || pip install -q axolotl
pip install -U "transformers>=4.57.0"

echo "==> Prepare SFT JSONL"
python scripts/prep_axolotl_sft.py \
  --dataset gittensor-model-hub/cuda-nsys-training \
  --out-dir data/axolotl \
  --min-quality 0.75

echo "==> Prepare DPO pairs (optional later)"
python scripts/prep_axolotl_dpo.py \
  --dataset gittensor-model-hub/cuda-nsys-training \
  --out-dir data/axolotl \
  --min-chosen-quality 0.80 || true

echo "==> Start Axolotl SFT"
# Prefer axolotl CLI; fall back to python -m
if command -v axolotl >/dev/null 2>&1; then
  nohup axolotl train configs/sft_axolotl.yml > logs/sft_train.log 2>&1 &
else
  nohup python -m axolotl.cli.train configs/sft_axolotl.yml > logs/sft_train.log 2>&1 &
fi
echo $! > logs/sft_train.pid
echo "PID $(cat logs/sft_train.pid)"
echo "Log: $ROOT/logs/sft_train.log"
echo "tail -f $ROOT/logs/sft_train.log"
