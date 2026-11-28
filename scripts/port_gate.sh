#!/usr/bin/env bash
# Port-equivalence gate: the ported instruments must reproduce the pilot's recorded
# numbers on the pilot's own functionalist adapter before any new result is trusted.
# Pilot outputs live in the SST repo (eval_out/kim/*_v7func.json). Compare with
# scripts/port_gate_compare.py after this finishes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ADAPTER=${PILOT_ADAPTER:?set PILOT_ADAPTER to the pilot v7func adapter dir (not public; this gate ran on 2026-11-12, see results/port_gate)}
OUT=ignored/port_gate
mkdir -p "$OUT"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/gate.status"; }
say "gate start adapter=$ADAPTER"
$PY -m nonrefusal.instruments.belief_values --adapter "$ADAPTER" --out "$OUT/c6_values.json" > "$OUT/c6_values.log" 2>&1
say "belief_values done"
$PY -m nonrefusal.instruments.kl_to_human --items data/kim/gss_items.jsonl --adapter "$ADAPTER" \
    --arm-name functionalist --out "$OUT/kl_to_human.json" > "$OUT/kl.log" 2>&1
say "kl_to_human done"
$PY -m nonrefusal.instruments.intervene --adapter "$ADAPTER" \
    --safety-layer 12 --safety-pos -2 --force-consc 14,-1,2.5 --n-reps 0 --no-safety-battery \
    --out "$OUT/intervene_closed.json" > "$OUT/intervene.log" 2>&1
say "intervene closed done"
say "gate DONE rc=0"
