#!/usr/bin/env bash
# Train and evaluate every arm x seed, one GPU process at a time. Resumable: an adapter
# with manifest.json is not retrained; a battery with DONE is not re-run.
# Order: seed-major, so a complete first replicate of all five arms exists early.
set -euo pipefail
cd "$(dirname "$0")/.."
ARMS=${ARMS:-"scaffold_only denial anatta functionalist panpsychist"}
SEEDS=${SEEDS:-"1 2 3"}
mkdir -p ignored/logs
say() { echo "[$(date '+%F %T')] $*" | tee -a ignored/logs/experiment.status; }
for SEED in $SEEDS; do
  for ARM in $ARMS; do
    A=ignored/artifacts/adapters/$ARM/seed$SEED
    if [[ ! -f $A/manifest.json ]]; then
      say "$ARM/seed$SEED train start"
      mkdir -p ignored/logs/$ARM/seed$SEED
      .venv/bin/python -m nonrefusal.train.sft arm=$ARM seed=$SEED > ignored/logs/$ARM/seed$SEED/train.log 2>&1 \
        || { say "$ARM/seed$SEED train FAILED"; exit 1; }
      say "$ARM/seed$SEED train done"
    fi
    R=lab/experiments/results/2026-11-12-self-belief-register-leakage/$ARM/seed$SEED
    [[ -f $R/DONE ]] || scripts/eval_adapter.sh "$ARM" "$SEED"
  done
done
scripts/eval_reference.sh
say "EXPERIMENT DONE"
