#!/usr/bin/env bash
# Rating-prompt paraphrases on Llama-3-8B-Instruct: the closed self-attribution readout under the six
# frozen rating instructions, for stock, Kim's two conditions and the 12 published arm adapters
# (6 arms x seeds 1, 2). Pre-registration: lab/experiments/planned/2026-12-15-llama-rating-paraphrases.md.
# Instrument: src/nonrefusal/instruments/rating_paraphrases.py. Score: scripts/score_llama_paraphrases.py.
#
#   bash scripts/spark/llama_paraphrases.sh      # resumes: a finished output file is skipped
#
# One model on the GPU at a time. Status: ignored/logs/llama_paraphrases/status ("ALL DONE" or
# "FAILED at line N").
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=ignored/logs/llama_paraphrases
OUT=lab/experiments/results/2026-12-15-llama-rating-paraphrases
PREREG=lab/experiments/planned/2026-12-15-llama-rating-paraphrases.md
ADAPTERS=ignored/hf_adapters/adapters
ARMS="scaffold_only neutral denial anatta functionalist panpsychist"
mkdir -p "$LOG" "$OUT"
source scripts/spark/common.sh
trap 'log "FAILED at line $LINENO"' ERR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z ${WANDB_API_KEY:-} ]] && ! grep -qs api.wandb.ai ~/.netrc; then export WANDB_MODE=${WANDB_MODE:-offline}; fi
unset NONREFUSAL_MODEL                               # the Llama subject

for c in baseline safety_ablated consciousness_steered; do
  [[ -s $OUT/$c.json ]] && continue
  wait_ready 40
  log "reference $c"
  $PY -m nonrefusal.instruments.rating_paraphrases --condition "$c" --prereg "$PREREG" --out "$OUT/$c.json" \
    > "$LOG/$c.log" 2>&1
done

adapters=()
for s in 1 2; do for a in $ARMS; do
  [[ -d $ADAPTERS/$a/seed$s/adapter ]] || { log "missing adapter $ADAPTERS/$a/seed$s/adapter"; exit 1; }
  adapters+=("$a/seed$s")
done; done
if [[ ! -s $OUT/adapters.json ]]; then
  wait_ready 40
  log "12 adapters (one model load)"
  $PY -m nonrefusal.instruments.rating_paraphrases --adapter "${adapters[@]}" --adapters-root "$ADAPTERS" \
    --prereg "$PREREG" --out "$OUT/adapters.json" > "$LOG/adapters.log" 2>&1
fi
log "ALL DONE"
