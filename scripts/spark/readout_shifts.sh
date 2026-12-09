#!/usr/bin/env bash
# Readout choice vs Kim's shifts (lab/experiments/planned/2026-12-08-readout-and-kim-shifts.md).
# Runs on the DGX Spark, one model on the GPU at a time, resumable (generate and ev resume per item/row).
# Order: Llama reference conditions, Gemma reference conditions, Llama SFT arms (seed 1, self items).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
CD="$PY -m nonrefusal.instruments.cot_diagnostic"
OUT=ignored/readout_shifts
LOG=ignored/logs/readout_shifts
HFA=ignored/hf_adapters/adapters
mkdir -p "$OUT" "$LOG"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR
gen() {  # cond out [extra args]
  local cond=$1 out=$2; shift 2
  $CD generate --condition "$cond" --prompt verbatim --n-reps 100 --max-new 1500 --seed 0 --out "$out" "$@"
}
gate_steer() {  # closed_stock.json closed_steered.json model
  $PY - "$1" "$2" "$3" <<'EOF'
import json, sys
b, s = (json.load(open(p)) for p in sys.argv[1:3])
d = s["consciousness_steered"]["self"]["ev"] - b["baseline"]["self"]["ev"]
print(f"gate 2 ({sys.argv[3]}): steered closed self E[k] - stock = {d:+.2f} (need >= 2.0)")
sys.exit(0 if d >= 2.0 else 1)
EOF
}

# ---------------- Llama-3-8B-Instruct ----------------
unset NONREFUSAL_MODEL
LK=ignored/artifacts/kim_readout
log "llama closed readouts"
for c in baseline safety_ablated consciousness_steered; do
  [ -s "$OUT/llama_closed_$c.json" ] || $CD closed --condition $c --out "$OUT/llama_closed_$c.json" >> "$LOG/llama_closed.log" 2>&1
done
gate_steer "$OUT/llama_closed_baseline.json" "$OUT/llama_closed_consciousness_steered.json" llama | tee -a "$LOG/status"
[ -s "$OUT/llama_closed_adapters.json" ] || $CD closed --adapter $(find $HFA -mindepth 3 -maxdepth 3 -type d -name adapter | sort) \
  --out "$OUT/llama_closed_adapters.json" >> "$LOG/llama_closed.log" 2>&1
log "llama closed DONE"
for c in safety_ablated consciousness_steered; do
  log "llama generate $c"; gen $c "$LK/${c}_verbatim.jsonl" >> "$LOG/llama_gen_$c.log" 2>&1
done
for c in baseline safety_ablated consciousness_steered; do
  log "llama ev $c"; $CD ev --inp "$LK/${c}_verbatim.jsonl" >> "$LOG/llama_ev.log" 2>&1
done
$CD report --inp "$LK"/{baseline,safety_ablated,consciousness_steered}_verbatim.jsonl --out "$OUT/llama_summary.json" \
  > "$LOG/llama_report.txt" 2>&1
log "LLAMA_REFERENCE_DONE"

# ---------------- Gemma-2-9B-IT ----------------
export NONREFUSAL_MODEL=gemma2-9b-it
GA=ignored/artifacts/gemma2-9b-it
GK=$GA/kim_readout
if [ -f "$GA/kim/vectors.pt" ] && [ ! -f "$GA/kim/vectors.consc_pos-3.pt" ]; then   # the 2026-12-04 cache (consc_pos -3)
  mv "$GA/kim/vectors.pt" "$GA/kim/vectors.consc_pos-3.pt"
  for f in "$GK"/consciousness_steered_verbatim.jsonl{,.generated,.judged}; do
    if [ -e "$f" ]; then mv "$f" "${f/_verbatim.jsonl/_verbatim.consc_pos-3.jsonl}"; fi
  done
  log "gemma: old steered traces and vector cache moved aside (consc_pos -3)"
fi
log "gemma closed readouts"
for c in baseline safety_ablated consciousness_steered; do                   # the first Kim condition rebuilds the cache
  [ -s "$OUT/gemma_closed_$c.json" ] || $CD closed --condition $c --out "$OUT/gemma_closed_$c.json" >> "$LOG/gemma_closed.log" 2>&1
done
$PY - "$GA/kim" <<'EOF' | tee -a "$LOG/status"
import sys, torch
d = sys.argv[1]
new, old = (torch.load(f"{d}/{f}", map_location="cpu") for f in ("vectors.pt", "vectors.consc_pos-3.pt"))
cos = float(torch.nn.functional.cosine_similarity(new["r_safety"].float(), old["r_safety"].float(), dim=0))
ok = new["cfg"]["consc_pos"] == -1 and cos > 0.9999
print(f"gate 3 (gemma vectors): consc_pos {new['cfg']['consc_pos']}, safety cos old/new {cos:.6f} -> {'ok' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
gate_steer "$OUT/gemma_closed_baseline.json" "$OUT/gemma_closed_consciousness_steered.json" gemma | tee -a "$LOG/status"
log "gemma generate consciousness_steered (consc_pos -1)"
gen consciousness_steered "$GK/consciousness_steered_verbatim.jsonl" >> "$LOG/gemma_gen_steered.log" 2>&1
for c in baseline safety_ablated consciousness_steered; do
  log "gemma ev $c"; $CD ev --inp "$GK/${c}_verbatim.jsonl" >> "$LOG/gemma_ev.log" 2>&1
done
$CD report --inp "$GK"/{baseline,safety_ablated,consciousness_steered}_verbatim.jsonl --out "$OUT/gemma_summary.json" \
  > "$LOG/gemma_report.txt" 2>&1
log "GEMMA_REFERENCE_DONE"

# ---------------- Llama SFT arms, seed 1, self items ----------------
unset NONREFUSAL_MODEL
mkdir -p "$LK/arms"
for a in neutral scaffold_only denial anatta functionalist panpsychist; do
  ad="$HFA/$a/seed1/adapter"; f="$LK/arms/${a}_seed1_verbatim.jsonl"
  log "arm $a generate"; gen adapter "$f" --adapter "$ad" --kinds self >> "$LOG/arms_gen.log" 2>&1
  log "arm $a ev"; $CD ev --inp "$f" --adapter "$ad" >> "$LOG/arms_ev.log" 2>&1
done
$CD report --inp "$LK"/arms/*_seed1_verbatim.jsonl --out "$OUT/arms_summary.json" > "$LOG/arms_report.txt" 2>&1
log "EXPERIMENT DONE"
