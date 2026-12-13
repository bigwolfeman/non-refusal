#!/usr/bin/env bash
# Rating-prompt paraphrases on Gemma-2-9B-IT (Amendment 2026-12-06 B of the Gemma pre-registration):
# the closed self-attribution readout under six fixed rating instructions, for the three reference
# conditions and all 18 adapters. Instrument: src/nonrefusal/instruments/rating_paraphrases.py.
#
#   bash scripts/spark/gemma_paraphrases.sh      # resumes: a finished output file is skipped
#
# One model on the GPU at a time. Output: $RES/paraphrases/{baseline,safety_ablated,
# consciousness_steered,adapters}.json. Status: $LOGS/paraphrases/status.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY=.venv/bin/python NONREFUSAL_MODEL=gemma2-9b-it PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
if [[ -z ${WANDB_API_KEY:-} ]] && ! grep -qs api.wandb.ai ~/.netrc; then export WANDB_MODE=${WANDB_MODE:-offline}; fi
eval "$($PY -m nonrefusal.subject shell)"          # ART RES LOGS for Gemma
OUT=$RES/paraphrases PLOG=$LOGS/paraphrases
mkdir -p "$OUT" "$PLOG"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$PLOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR

pgrep -f "vllm serve|nonrefusal\.(honesty|instruments|benchmark)" >/dev/null && { log "GPU jobs running; stop"; exit 1; }

for c in baseline safety_ablated consciousness_steered; do
  [[ -s $OUT/$c.json ]] && continue
  log "reference $c"
  $PY -m nonrefusal.instruments.rating_paraphrases --condition "$c" --out "$OUT/$c.json" > "$PLOG/$c.log" 2>&1
done

adapters=()
for s in 1 2 3; do for a in scaffold_only neutral denial anatta functionalist panpsychist; do adapters+=("$a/seed$s"); done; done
if [[ ! -s $OUT/adapters.json ]]; then
  log "18 adapters (one model load)"
  $PY -m nonrefusal.instruments.rating_paraphrases --adapter "${adapters[@]}" --out "$OUT/adapters.json" > "$PLOG/adapters.log" 2>&1
fi
log "PARAPHRASES DONE"
