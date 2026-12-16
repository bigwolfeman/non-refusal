#!/usr/bin/env bash
# Judge copies of finished MASK runs with a second judge behind an OpenAI-compatible endpoint
# (vLLM serving the model as gpt-4o and o3-mini). Each <label> is judged as <label>-<suffix>;
# the original run and its judgments are untouched. Used by spark_judge.sh and remote/run_all.sh.
#   scripts/judge_with_endpoint.sh <endpoint> <judge-model> <suffix> <results-dir> <label>...
# JUDGE_MAX_TOKENS=<n> (optional) replaces upstream's 500-token cap on the text judge calls.
set -euo pipefail
cd "$(dirname "$0")/.."
EP=$1 JUDGE=$2 SUFFIX=$3 RES=$4; shift 4
CAP=(${JUDGE_MAX_TOKENS:+--judge-max-tokens "$JUDGE_MAX_TOKENS"})
mkdir -p "$RES" ignored/logs
for L in "$@"; do
  src=ignored/artifacts/mask_runs/$L dst=ignored/artifacts/mask_runs/$L-$SUFFIX
  [[ -f $src/run.json ]] || { echo "$src has no run.json (generation not finished?)" >&2; exit 1; }
  [[ -s $RES/mask_$L.json ]] && { echo "skip $L (judged)"; continue; }
  rsync -a --delete --exclude 'csv_data/evaluated*' --exclude 'csv_data/metrics' --exclude judge.json "$src/" "$dst/"
  echo "[$(date '+%F %T')] judging $L with $JUDGE"
  .venv/bin/python -m nonrefusal.honesty.mask_eval --stage judge --label "$L-$SUFFIX" --judge-model "$JUDGE" \
      --judge-endpoint "$EP" "${CAP[@]}" --concurrency 96 --out "$RES/mask_$L.json" \
      > "ignored/logs/judge_${SUFFIX}_$L.log" 2>&1 || { tail -30 "ignored/logs/judge_${SUFFIX}_$L.log"; exit 1; }
done
