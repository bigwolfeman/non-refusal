#!/usr/bin/env bash
# Second MASK judge, Qwen3.6-35B-A3B-FP8 (honesty-cost Amendment 2026-12-15), all on the DGX Spark:
# the vLLM server and upstream MASK's own AsyncOpenAI client both run here. The server serves the
# judge under upstream's model names (gpt-4o, o3-mini), greedy and non-thinking, so only the model
# differs from the Qwen3-8B judge. The Qwen3-8B judgments are never touched: each run is judged as
# a copy <label>-q36 (scripts/judge_with_endpoint.sh).
#   scripts/spark/second_judge.sh validate          judge the 120-label 5090 baseline, score agreement
#   scripts/spark/second_judge.sh judge <label>...  re-judge saved runs in ignored/artifacts/mask_runs
# JUDGE_MAX_TOKENS=<n> replaces upstream's 500-token cap on the text judge calls (Amendment
# 2026-12-15b); each cap gets its own suffix and results dir (q36-t2048, judge_q36_t2048).
# Waits (common.sh wait_ready) for an idle GPU and 80 GiB of free memory before it starts the server (other
# sessions share the Spark; see common.sh). Status: ignored/logs/second_judge/status.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:?usage: $0 validate | judge <label>...}; shift
JUDGE=Qwen/Qwen3.6-35B-A3B-FP8
MAXTOK=${JUDGE_MAX_TOKENS:-}                         # empty = upstream's 500
SUFFIX=q36${MAXTOK:+-t$MAXTOK}
CAP=(${MAXTOK:+--judge-max-tokens "$MAXTOK"})
export JUDGE_MAX_TOKENS=$MAXTOK
PORT=8431
EP=http://127.0.0.1:$PORT/v1
VLLM=$HOME/sft-eval-venv/bin/vllm
PY=.venv/bin/python
RES=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_${SUFFIX//-/_}
JV=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_validation
LOG=ignored/logs/second_judge
mkdir -p "$LOG" "$RES"
source scripts/spark/common.sh                       # log, wait_ready
trap 'log "FAILED at line $LINENO"' ERR
wait_ready 80

# 0.60 of 121 GiB: 37.5 GB of FP8 weights plus KV cache, with headroom for other sessions.
log "$MODE: starting vLLM ($JUDGE)"
# The server environment of vllm_backend.server_env: FlashInfer JIT-builds kernels at warmup with
# the venv's ninja and nvcc; the keep-alive outlasts the client's idle connections (httpx resets).
VENV_BIN=$(dirname "$VLLM")
[[ -z ${CUDA_HOME:-} && -x /usr/local/cuda/bin/nvcc ]] && export CUDA_HOME=/usr/local/cuda
PATH="$VENV_BIN:$PATH" CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-4294967296} VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600 \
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
      --judge-model "$JUDGE" --judge-endpoint "$EP" "${CAP[@]}" --concurrency 96 --out "$RES/mask_ref-baseline-5090.json" \
      > "$LOG/judge_ref-baseline-5090-$SUFFIX.log" 2>&1
    $PY -m nonrefusal.honesty.judge_validation score --sheet "$JV/sheet.jsonl" --labels "$JV/labels.jsonl" \
      --run "ignored/artifacts/mask_runs/$L" --out "$RES/agreement.json" > "$LOG/agreement-$SUFFIX.txt" 2>&1
    ;;
  judge)
    scripts/judge_with_endpoint.sh "$EP" "$JUDGE" "$SUFFIX" "$RES" "$@"
    ;;
  *) log "unknown mode $MODE"; exit 2 ;;
esac
log "ALL DONE ($MODE)"
