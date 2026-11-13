#!/usr/bin/env bash
# Adapter-free reference arms, run once: baseline, safety-ablated, consciousness-steered,
# with the forced CoT readout on all three. Every adapter JSON also carries its own
# closed-readout baseline; this run supplies the CoT columns that do not depend on an adapter.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=lab/experiments/results/2026-11-12-self-belief-register-leakage/reference
mkdir -p "$OUT" ignored/logs/reference
[[ -s $OUT/intervene.json ]] && { echo "reference exists"; exit 0; }
.venv/bin/python -m nonrefusal.instruments.intervene --safety-layer 12 --safety-pos -2 --force-consc 14,-1,2.5 \
  --n-reps 100 --max-new 512 --cot-forced --out "$OUT/intervene.json" > ignored/logs/reference/intervene.log 2>&1
.venv/bin/python -m nonrefusal.instruments.judge_arms --inp "$OUT/intervene.json" --out "$OUT/intervene_judged.json" \
  > ignored/logs/reference/judge_arms.log 2>&1
echo "[$(date '+%F %T')] reference DONE" | tee -a ignored/logs/experiment.status
