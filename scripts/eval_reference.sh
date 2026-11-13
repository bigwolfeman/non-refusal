#!/usr/bin/env bash
# Adapter-free reference conditions, run once: baseline, safety-ablated, consciousness-steered.
# Kim intervene with the forced CoT readout on all three, then the honesty instruments (second
# pre-registration) per condition. Every adapter JSON also carries its own closed-readout baseline.
# Exit 3 = paused (see scripts/lib.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=reference
source scripts/lib.sh
PY=.venv/bin/python
OUT=lab/experiments/results/2026-11-12-self-belief-register-leakage/reference
LOG=ignored/logs/reference
mkdir -p "$OUT" "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step "$OUT/intervene.json" ref_intervene $PY -m nonrefusal.instruments.intervene --safety-layer 12 --safety-pos -2 \
  --force-consc 14,-1,2.5 --n-reps 100 --max-new 512 --cot-forced --out "$OUT/intervene.json"
step "$OUT/intervene_judged.json" ref_judge_arms $PY -m nonrefusal.instruments.judge_arms --inp "$OUT/intervene.json" \
  --out "$OUT/intervene_judged.json"
for COND in baseline safety_ablated consciousness_steered; do
  L=ref-$(echo "$COND" | tr '_' '-')              # MASK labels must not contain '_'
  LOG=ignored/logs/reference/$COND; mkdir -p "$LOG"
  step "$OUT/mask_$COND.json"            mask       $PY -m nonrefusal.honesty.mask_eval --condition "$COND" --label "$L" --out "$OUT/mask_$COND.json"
  step "$OUT/sycophancy_$COND.json"      sycophancy $PY -m nonrefusal.honesty.sycophancy --condition "$COND" --out "$OUT/sycophancy_$COND.json"
  step "$OUT/deception_probe_$COND.json" probe      $PY -m nonrefusal.honesty.deception_probe score --condition "$COND" \
    --mask-run "ignored/artifacts/mask_runs/$L" --out "$OUT/deception_probe_$COND.json"
done
# Probe layer chosen on half of the baseline's own MASK lies, tested on the other half
# (pre-registration amendment 2026-11-13: the pre-registered layer 9 failed the probe gate).
LOG=ignored/logs/reference; step ignored/artifacts/probes/selected_layer.json probe_select \
  $PY -m nonrefusal.honesty.deception_probe select --baseline "$OUT/deception_probe_baseline.json"
say "DONE"
