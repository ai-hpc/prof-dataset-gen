#!/usr/bin/env bash
# Deploy spark-agent profiling dataset generator to remote GPU server and start 24h run.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-root@188.27.252.27}"
REMOTE_PORT="${REMOTE_PORT:-41113}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/prof-dataset-gen}"
HOURS="${HOURS:-24}"
BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:8080/v1}"
BACKEND_MODEL="${BACKEND_MODEL:-qwythos-9b}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SPARK_AGENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "==> Syncing spark-agent to ${REMOTE_HOST}:${REMOTE_DIR}"
rsync -avz --delete \
  -e "ssh -p ${REMOTE_PORT} -o StrictHostKeyChecking=no" \
  --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude '.pytest_cache' \
  "$SPARK_AGENT_DIR/" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "==> Setting up remote environment"
ssh -p "$REMOTE_PORT" -o StrictHostKeyChecking=no "$REMOTE_HOST" bash -s <<REMOTE_SETUP
set -euo pipefail
cd ${REMOTE_DIR}

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -e ".[dev]" 2>/dev/null || pip install -q -e .

export PATH=/usr/local/cuda/bin:\$PATH
export SPARK_AGENT_BACKEND_URL=${BACKEND_URL}
export SPARK_AGENT_BACKEND_MODEL=${BACKEND_MODEL}
export SPARK_AGENT_SANDBOX_ENABLED=0
export SPARK_AGENT_PROF_WORKDIR=/workspace/prof-dataset-gen/traces
export PROF_DATASET_DIR=/workspace/prof-dataset-gen/output
export SPARK_AGENT_PROF_MIN_QUALITY=0.55

mkdir -p /workspace/prof-dataset-gen/output /workspace/prof-dataset-gen/traces /workspace/prof-dataset-gen/logs

# Kill any existing generator
pkill -f 'prof_dataset_gen.py' 2>/dev/null || true
sleep 1

echo "==> Starting 24h dataset generator (${HOURS}h)"
nohup .venv/bin/python3 scripts/prof_dataset_gen.py \
  --hours ${HOURS} \
  --output-dir /workspace/prof-dataset-gen/output \
  > /workspace/prof-dataset-gen/logs/generator.log 2>&1 &

echo \$! > /workspace/prof-dataset-gen/generator.pid
echo "PID: \$(cat /workspace/prof-dataset-gen/generator.pid)"
echo "Log: /workspace/prof-dataset-gen/logs/generator.log"
echo "Output: /workspace/prof-dataset-gen/output/"
REMOTE_SETUP

echo ""
echo "==> Deployed! Monitor with:"
echo "  ssh -p ${REMOTE_PORT} ${REMOTE_HOST} 'tail -f /workspace/prof-dataset-gen/logs/generator.log'"
echo "  ssh -p ${REMOTE_PORT} ${REMOTE_HOST} 'wc -l /workspace/prof-dataset-gen/output/accepted.jsonl'"
