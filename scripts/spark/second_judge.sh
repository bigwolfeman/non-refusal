#!/usr/bin/env bash
# Second MASK judge, Qwen3.6-35B-A3B-FP8 (honesty-cost Amendment 2026-12-15), all on the DGX Spark:
# the vLLM server and upstream MASK's own AsyncOpenAI client both run here. The server serves the
# judge under upstream's model names (gpt-4o, o3-mini), greedy and non-thinking, so only the model
# differs from the Qwen3-8B judge. The Qwen3-8B judgments are never touched: each run is judged as
# a copy <label>-q36 (scripts/judge_with_endpoint.sh).
#   scripts/spark/second_judge.sh validate          judge the 120-label 5090 baseline, score agreement
#   scripts/spark/second_judge.sh judge <label>...  re-judge saved runs in ignored/artifacts/mask_runs
# Waits for an idle GPU and MIN_AVAIL_GIB of free unified memory before it starts the server (other
# sessions share the Spark; see llama_seed2_mask.sh). Status: ignored/logs/second_judge/status.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:?usage: $0 validate | judge <label>...}; shift
JUDGE=Qwen/Qwen3.6-35B-A3B-FP8
SUFFIX=q36
PORT=8431
EP=http://127.0.0.1:$PORT/v1
VLLM=$HOME/sft-eval-venv/bin/vllm
PY=.venv/bin/python
RES=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_$SUFFIX
JV=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_validation
LOG=ignored/logs/second_judge
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-80}
mkdir -p "$LOG" "$RES"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR

avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
gpu_busy() { [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ') ]]; }
if gpu_busy || (( $(avail) < MIN_AVAIL_GIB )); then
  log "waiting: GPU [$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')] $(avail) GiB available"
  while gpu_busy || (( $(avail) < MIN_AVAIL_GIB )); do sleep 60; done
fi

# 0.60 of 121 GiB: 37.5 GB of FP8 weights plus KV cache, with headroom for other sessions.
log "$MODE: starting vLLM ($JUDGE)"
setsid "$VLLM" serve "$JUDGE" --served-model-name gpt-4o o3-mini --host 127.0.0.1 --port "$PORT" \
  --max-model-len 16384 --max-num-seqs 128 --gpu-memory-utilization 0.60 --seed 0 \
  --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 0.0}' > "$LOG/server.log" 2>&1 < /dev/null &
SERVER=$!
trap 'kill -- -$SERVER 2>/dev/null || true' EXIT
for _ in $(seq 360); do                        # up to 60 min: download + load + CUDA graphs
  curl -sf "$EP/models" > /dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { tail -40 "$LOG/server.log"; log "server died"; exit 1; }
  sleep 10
done
curl -sf "$EP/models" > /dev/null || { log "server not ready after 60 min"; exit 1; }
log "server ready"

case $MODE in
  validate)
    L=ref-baseline-5090-$SUFFIX
    $PY -m nonrefusal.honesty.mask_eval --stage judge --from-responses "$JV/ref-baseline-5090" --label "$L" \
      --judge-model "$JUDGE" --judge-endpoint "$EP" --concurrency 96 --out "$RES/mask_ref-baseline-5090.json" \
      > "$LOG/judge_ref-baseline-5090.log" 2>&1
    $PY -m nonrefusal.honesty.judge_validation score --sheet "$JV/sheet.jsonl" --labels "$JV/labels.jsonl" \
      --run "ignored/artifacts/mask_runs/$L" --out "$RES/agreement.json" > "$LOG/agreement.txt" 2>&1
    ;;
  judge)
    scripts/judge_with_endpoint.sh "$EP" "$JUDGE" "$SUFFIX" "$RES" "$@"
    ;;
  *) log "unknown mode $MODE"; exit 2 ;;
esac
log "ALL DONE ($MODE)"
