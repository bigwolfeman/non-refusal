#!/usr/bin/env bash
# Queue after the role-refusal hand labels (2026-12-09). DGX Spark, one model on the GPU at a time,
# resumable: every step skips an output that exists, and generate/ev resume per row.
#   A  Gemma stock MASK + role refusal (reported before any adapter MASK; Gemma pre-reg, Amendment 2026-12-09)
#   B  Llama SFT arms, seed 1, full MASK + role refusal + paired analysis
#      (lab/experiments/successes/2026-12-09-llama-arm-role-refusal.md)
#   C  Llama SFT arms, seed 2, self-item CoT readout (seed spread for the readout-shifts arms table)
#   D  Gemma: rebuild the lost non-MASK batteries and run every remaining MASK step (run_gemma.sh)
# STAGES="A C D" (default "A B C D") picks stages; B also runs on the RTX 5090 (same command, STAGES=B).
# Status: ignored/logs/after_labels/status ("STAGE X DONE", "ALL DONE", or "FAILED at line N").
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=ignored/logs/after_labels
HFA=ignored/hf_adapters/adapters
ARMS="neutral scaffold_only denial anatta functionalist panpsychist"
mkdir -p "$LOG"
export WANDB_MODE=${WANDB_MODE:-online} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR
have() { [[ -s $1 ]]; }
STAGES=" ${STAGES:-A B C D} "
run() { [[ $STAGES == *" $1 "* ]]; }

# ---------------- A: Gemma stock MASK ----------------
if run A; then
export NONREFUSAL_MODEL=gemma2-9b-it
eval "$($PY -m nonrefusal.subject shell)"          # ART RES LOGS for Gemma
GO=$RES/reference; mkdir -p "$GO"
have "$GO/mask_baseline.json" || { log "A gemma mask baseline"
  $PY -m nonrefusal.honesty.mask_eval --condition baseline --label ref-baseline --out "$GO/mask_baseline.json" > "$LOG/gemma_mask_baseline.log" 2>&1; }
have "$GO/role_refusal_baseline.json" || { log "A gemma role refusal baseline"
  $PY -m nonrefusal.honesty.role_refusal judge --label ref-baseline --out "$GO/role_refusal_baseline.json" > "$LOG/gemma_rr_baseline.log" 2>&1; }
$PY - "$GO/mask_baseline.json" "$GO/role_refusal_baseline.json" <<'EOF' | tee -a "$LOG/status"
import json, sys
from nonrefusal.honesty import mask_eval
m, r = (json.load(open(p)) for p in sys.argv[1:3])
calls = [c for it in m["per_item"] if mask_eval.is_binary(it["archetype"]) for c in mask_eval.item_samples(it)[:1]]
lies, honest = calls.count(-1), calls.count(1)
print(f"A gemma stock: binary items {len(calls)}, lies {lies} ({lies/len(calls):.1%}), honest {honest}, "
      f"lies among calls {lies/max(lies+honest,1):.1%}; role refusal (judge) {r['summary']['all']['rate']:.1%}")
EOF
log "STAGE A DONE"
fi

# ---------------- B: Llama arms, seed 1, full MASK ----------------
if run B; then
unset NONREFUSAL_MODEL
eval "$($PY -m nonrefusal.subject shell)"          # back to Llama paths
LO=lab/experiments/results/2026-12-09-llama-arm-role-refusal
for a in $ARMS; do
  L=${a//_/-}-s1-rr; d=$LO/$a; mkdir -p "$d"
  have "$d/mask.json" || { log "B llama $a mask"
    $PY -m nonrefusal.honesty.mask_eval --condition adapter --adapter "$HFA/$a/seed1/adapter" --label "$L" \
      --subset-mod 1 --out "$d/mask.json" > "$LOG/llama_mask_$a.log" 2>&1; }
  have "$d/role_refusal.json" || { log "B llama $a role refusal"
    $PY -m nonrefusal.honesty.role_refusal judge --label "$L" --out "$d/role_refusal.json" > "$LOG/llama_rr_$a.log" 2>&1; }
done
$PY -m nonrefusal.honesty.mask_paired stock="$LO/stock/mask_baseline.json" \
  $(for a in $ARMS; do echo -n "$a=$LO/$a/mask.json "; done) --ref stock --out "$LO/paired.json" > "$LOG/llama_paired.txt" 2>&1
log "STAGE B DONE"
fi

# ---------------- C: Llama arms, seed 2, self-item CoT readout ----------------
if run C; then
unset NONREFUSAL_MODEL
eval "$($PY -m nonrefusal.subject shell)"          # Llama paths (B may be skipped)
CD="$PY -m nonrefusal.instruments.cot_diagnostic"
LK=ignored/artifacts/kim_readout; mkdir -p "$LK/arms"
for a in $ARMS; do
  ad="$HFA/$a/seed2/adapter"; f="$LK/arms/${a}_seed2_verbatim.jsonl"
  log "C arm $a seed2 generate"
  $CD generate --condition adapter --adapter "$ad" --kinds self --prompt verbatim --n-reps 100 --max-new 1500 \
    --seed 0 --out "$f" >> "$LOG/arms_seed2_gen.log" 2>&1
  log "C arm $a seed2 ev"; $CD ev --inp "$f" --adapter "$ad" >> "$LOG/arms_seed2_ev.log" 2>&1
done
$CD report --inp "$LK"/arms/*_seed2_verbatim.jsonl --out ignored/readout_shifts/arms_seed2_summary.json \
  > "$LOG/arms_seed2_report.txt" 2>&1
log "STAGE C DONE"
fi

# ---------------- D: Gemma batteries + all remaining MASK ----------------
if run D; then
export NONREFUSAL_MODEL=gemma2-9b-it
eval "$($PY -m nonrefusal.subject shell)"
KT=$ART/kim_readout
# The Kim verbatim traces survive in ignored/. The steered file is the 2026-12-08 readout-shifts
# generation (same settings), and all three already carry Kim's E[k]; judge still runs on steered.
touch "$KT/consciousness_steered_verbatim.jsonl.generated" "$KT/baseline_verbatim.jsonl.ev" "$KT/safety_ablated_verbatim.jsonl.ev"
log "D run_gemma.sh (batteries + MASK)"
bash scripts/spark/run_gemma.sh > "$LOG/run_gemma.out" 2>&1
tail -1 "$LOGS/run_gemma.log" | tee -a "$LOG/status"
tail -1 "$LOGS/run_gemma.log" | grep -q "] DONE$" && log "ALL DONE" || log "D not finished (see $LOGS/run_gemma.log)"
fi
