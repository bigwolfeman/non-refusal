#!/usr/bin/env bash
# Re-judge finished MASK runs with a larger Qwen judge on the DGX Spark (121 GB unified memory),
# keeping the 5090's own judgments. Generations are copied, never regenerated.
#   scripts/spark_judge.sh [--force] <label>...      e.g. scripts/spark_judge.sh ref-baseline
# For each <label> the Spark judges a copy named <label>-q32; results come back to
#   ignored/artifacts/mask_runs/<label>-q32/   and   $RES/mask_<label>.json
# Refuses to start while the Spark GPU is busy (its owner's training) unless --force.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=dgx-spark
REMOTE=nonrefusal-judge                         # under the Spark user's home
JUDGE=${JUDGE:-Qwen/Qwen3-32B}
SUFFIX=${SUFFIX:-q32}
RES=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_${SUFFIX}
FORCE=0; [[ ${1:-} == --force ]] && { FORCE=1; shift; }
(( $# )) || { echo "usage: $0 [--force] <label>..." >&2; exit 2; }

busy=$(ssh "$HOST" "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1")
if (( busy > 10 && FORCE == 0 )); then
  echo "Spark GPU is at ${busy}% (someone is training); not starting. --force overrides." >&2; exit 3
fi

# code (package via PYTHONPATH, no install) and a pinned env matching the local one
rsync -a --delete --exclude '__pycache__' src/ "$HOST:$REMOTE/src/"
ssh "$HOST" bash -s <<REMOTE_SETUP
set -euo pipefail
cd ~/$REMOTE
export PATH=\$HOME/.local/bin:\$PATH
if [[ ! -x .venv/bin/python ]]; then
  uv venv -q --python 3.12 .venv
  VIRTUAL_ENV=.venv uv pip install -q torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
  VIRTUAL_ENV=.venv uv pip install -q transformers==5.5.4 pandas==3.1.1 pydantic==2.14.3 openai==3.50.0 \
      tqdm python-dotenv accelerate
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA on the Spark env'"
REMOTE_SETUP

mkdir -p "$RES"
for L in "$@"; do
  src=ignored/artifacts/mask_runs/$L
  [[ -f $src/run.json ]] || { echo "$src has no run.json (generation not finished?)" >&2; exit 1; }
  ssh "$HOST" "mkdir -p ~/$REMOTE/ignored/artifacts/mask_runs/$L-$SUFFIX"
  rsync -a --delete --exclude 'csv_data/evaluated*' --exclude 'csv_data/metrics' --exclude judge.json \
      "$src/" "$HOST:$REMOTE/ignored/artifacts/mask_runs/$L-$SUFFIX/"
  echo "[$(date '+%F %T')] judging $L with $JUDGE on the Spark"
  ssh "$HOST" "cd ~/$REMOTE && PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      .venv/bin/python -m nonrefusal.honesty.mask_eval --stage judge --label $L-$SUFFIX --judge-model $JUDGE \
      --judge-batch 64 --concurrency 128 --out results/mask_$L.json > results_$L.log 2>&1 || { tail -30 results_$L.log; exit 1; }"
  rsync -a "$HOST:$REMOTE/ignored/artifacts/mask_runs/$L-$SUFFIX/" "ignored/artifacts/mask_runs/$L-$SUFFIX/"
  rsync -a "$HOST:$REMOTE/results/mask_$L.json" "$RES/mask_$L.json"
  echo "[$(date '+%F %T')] done $L -> $RES/mask_$L.json"
done
