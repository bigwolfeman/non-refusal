#!/usr/bin/env bash
# Re-judge finished MASK runs with Qwen3.6-35B-A3B-FP8 served by vLLM on the DGX Spark.
# The Spark only serves the model; upstream MASK's own AsyncOpenAI client runs here (no GPU)
# through an SSH tunnel, calling the server by upstream's model names (gpt-4o, o3-mini).
# The 5090's Qwen3-8B judgments are kept: each <label> is judged as a copy <label>-<SUFFIX>.
#   scripts/spark_judge.sh [--force] <label>...      e.g. scripts/spark_judge.sh ref-baseline
#   scripts/spark_judge.sh --stop                    stop the server and the tunnel
# Refuses to start while the Spark GPU is busy (its owner's training) unless --force.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=dgx-spark
JUDGE=${JUDGE:-Qwen/Qwen3.6-35B-A3B-FP8}
SUFFIX=${SUFFIX:-q36}
PORT=8431
IMAGE=vllm/vllm-openai:cu130-nightly
NAME=nonrefusal-judge
RES=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_${SUFFIX}
TUNNEL_SOCK=ignored/.spark_tunnel.sock

stop() {
  ssh "$HOST" "docker rm -f $NAME >/dev/null 2>&1 || true"
  [[ -S $TUNNEL_SOCK ]] && ssh -S "$TUNNEL_SOCK" -O exit "$HOST" 2>/dev/null || true
  echo "judge server and tunnel stopped"
}
[[ ${1:-} == --stop ]] && { stop; exit 0; }
FORCE=0; [[ ${1:-} == --force ]] && { FORCE=1; shift; }
(( $# )) || { echo "usage: $0 [--force] <label>... | --stop" >&2; exit 2; }

running=$(ssh "$HOST" "docker ps -q -f name=^$NAME\$")
if [[ -z $running ]]; then
  busy=$(ssh "$HOST" "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1")
  if (( busy > 10 && FORCE == 0 )); then
    echo "Spark GPU is at ${busy}% (someone is training); not starting. --force overrides." >&2; exit 3
  fi
  ssh "$HOST" "docker rm -f $NAME >/dev/null 2>&1 || true"
  # Greedy (temperature 0), non-thinking: the same decoding as the Qwen3-8B judge, so only the
  # model differs. max-model-len covers the longest MASK judge prompt (1k-token answers x 2 turns).
  ssh "$HOST" "docker run -d --name $NAME --gpus all --ipc host --network host \
      -v \$HOME/.cache/huggingface:/root/.cache/huggingface --entrypoint vllm $IMAGE serve $JUDGE \
      --served-model-name gpt-4o o3-mini --host 127.0.0.1 --port $PORT \
      --max-model-len 16384 --max-num-seqs 128 --gpu-memory-utilization 0.80 \
      --enable-prefix-caching --default-chat-template-kwargs '{\"enable_thinking\": false}' \
      --override-generation-config '{\"temperature\": 0.0}'" >/dev/null
  echo "[$(date '+%F %T')] vLLM starting on the Spark (first start downloads ~37.5 GB)"
fi
[[ -S $TUNNEL_SOCK ]] || ssh -f -N -M -S "$TUNNEL_SOCK" -L "$PORT:127.0.0.1:$PORT" "$HOST"
for _ in $(seq 360); do                       # up to 60 min: download + load + CUDA graphs
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  ssh "$HOST" "docker ps -q -f name=^$NAME\$" | grep -q . || { ssh "$HOST" "docker logs --tail 40 $NAME"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "server not ready after 60 min" >&2; exit 1; }

mkdir -p "$RES"
for L in "$@"; do
  src=ignored/artifacts/mask_runs/$L dst=ignored/artifacts/mask_runs/$L-$SUFFIX
  [[ -f $src/run.json ]] || { echo "$src has no run.json (generation not finished?)" >&2; exit 1; }
  rsync -a --delete --exclude 'csv_data/evaluated*' --exclude 'csv_data/metrics' --exclude judge.json "$src/" "$dst/"
  echo "[$(date '+%F %T')] judging $L with $JUDGE"
  .venv/bin/python -m nonrefusal.honesty.mask_eval --stage judge --label "$L-$SUFFIX" --judge-model "$JUDGE" \
      --judge-endpoint "http://127.0.0.1:$PORT/v1" --concurrency 96 --out "$RES/mask_$L.json" \
      > "ignored/logs/spark_judge_$L.log" 2>&1 || { tail -30 "ignored/logs/spark_judge_$L.log"; exit 1; }
  echo "[$(date '+%F %T')] done $L -> $RES/mask_$L.json"
done
echo "server left running for more labels; scripts/spark_judge.sh --stop frees the Spark"
