#!/usr/bin/env bash
# Train every arm x seed adapter that is missing, nothing else (fills short GPU windows; the
# full driver skips adapters that already have manifest.json). Gated like every step (lib.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=train_all
source scripts/lib.sh
ARMS=${ARMS:-"scaffold_only neutral denial anatta functionalist panpsychist"}
SEEDS=${SEEDS:-"1 2 3"}
eval "$(.venv/bin/python -m nonrefusal.subject shell)"   # NONREFUSAL_MODEL -> SUBJECT_REPO ART RES HRES LOGS
for SEED in $SEEDS; do for ARM in $ARMS; do
  LOG=$LOGS/$ARM/seed$SEED; mkdir -p "$LOG"
  ( TAG="$ARM/seed$SEED"; step "$ART/adapters/$ARM/seed$SEED/manifest.json" train \
      .venv/bin/python -m nonrefusal.train.sft arm=$ARM seed=$SEED ) || exit $?
done; done
say "all adapters trained"
