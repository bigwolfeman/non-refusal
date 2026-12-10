#!/usr/bin/env bash
# Gemma-2-9B-IT MASK, every condition, on the vLLM backend (Gemma pre-registration, Amendment
# 2026-12-10). DGX Spark, one model on the GPU at a time: run it alone (no run_gemma.sh workers).
# Resumable: every step skips an output that exists.
#   G0  backend gates: LoRA equivalence check (HF vs vLLM, with a no-LoRA control); HF-judged stock
#       kept as mask_baseline_hfjudge.json, stock re-judged with the vLLM judge, judge agreement
#   G1  stock generated with vLLM (ref-baseline-vllm): the reference for adapter comparisons, and
#       the generation-backend check against the HF stock run
#   G3  18 adapters, seed-major: vLLM generation + vLLM judge (model config defaults); first,
#       because the main prediction compares adapters
#   G2  safety-ablated and consciousness-steered: HF generation (forward hooks), vLLM judge; last
#       (3.4 h of HF generation each)
# Role refusal stays on the HF judge (4 new tokens per reply, minutes per condition).
# Afterwards run_gemma.sh (batteries) skips every MASK output made here.
# Status: ignored/logs/gemma_mask/status ("ALL DONE" or "FAILED at line N").
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export NONREFUSAL_MODEL=gemma2-9b-it PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=${WANDB_MODE:-online}
eval "$($PY -m nonrefusal.subject shell)"          # ART RES LOGS for Gemma
LOG=ignored/logs/gemma_mask; mkdir -p "$LOG"
GO=$RES/reference
VB=$RES/vllm_backend; mkdir -p "$VB"
RUNS=$ART/mask_runs
SEEDS=${SEEDS:-"1 2 3"}
ARMS="scaffold_only neutral denial anatta functionalist panpsychist"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR
have() { [[ -s $1 ]]; }
[[ -f ignored/STOP ]] && { log "ignored/STOP exists; remove it to run"; exit 3; }
mask() {  # mask <out> <logname> <mask_eval args...>
  local out=$1 name=$2; shift 2
  have "$out" && return 0
  log "mask $name"; $PY -m nonrefusal.honesty.mask_eval "$@" --out "$out" > "$LOG/mask_$name.log" 2>&1
}
rr() {  # rr <out> <label>
  have "$1" && return 0
  log "role refusal $2"; $PY -m nonrefusal.honesty.role_refusal judge --label "$2" --out "$1" > "$LOG/rr_$2.log" 2>&1
}

# ---------------- G0: backend gates ----------------
have "$VB/lora_check_denial_s1.json" || { log "G0 LoRA equivalence check (denial seed1)"
  $PY -m nonrefusal.honesty.vllm_check lora --adapter "$ART/adapters/denial/seed1/adapter" \
    --run-dir "$RUNS/ref-baseline" --out "$VB/lora_check_denial_s1.json" > "$LOG/lora_check.log" 2>&1; }
$PY - "$VB/lora_check_denial_s1.json" <<'EOF' | tee -a "$LOG/status"
import json, sys
r = json.load(open(sys.argv[1]))
m, c = r["matched"], r["control_mismatched"]
print("G0 lora check top1: matched base %.4f lora %.4f | control %.4f %.4f | exact base %.2f lora %.2f" % (
      m["base"]["top1_mean"], m["lora"]["top1_mean"], c["vllm_base_vs_hf_lora"]["top1_mean"],
      c["vllm_lora_vs_hf_base"]["top1_mean"], m["base"]["exact"], m["lora"]["exact"]))
ok = m["lora"]["top1_mean"] > c["vllm_base_vs_hf_lora"]["top1_mean"] and m["base"]["top1_mean"] > c["vllm_lora_vs_hf_base"]["top1_mean"]
sys.exit(0 if ok else 1)    # gate: each matched pair must beat its mismatched control
EOF
if ! have "$GO/mask_baseline_hfjudge.json"; then
  log "G0 keep the HF-judged stock run"
  rm -rf "$RUNS/ref-baseline-hfjudge"; cp -a "$RUNS/ref-baseline" "$RUNS/ref-baseline-hfjudge"
  $PY - "$GO/mask_baseline.json" "$GO/mask_baseline_hfjudge.json" "$RUNS/ref-baseline-hfjudge" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); m["run_dir"] = sys.argv[3]
json.dump(m, open(sys.argv[2], "w"), indent=1, default=str)
EOF
  cp "$GO/role_refusal_baseline.json" "$GO/role_refusal_baseline_hfjudge.json"
  rm "$GO/mask_baseline.json"
fi
mask "$GO/mask_baseline.json" ref-baseline-rejudge --condition baseline --label ref-baseline --judge-backend vllm
have "$VB/judge_agreement_stock.json" || { log "G0 judge agreement HF vs vLLM"
  $PY -m nonrefusal.honesty.vllm_check judge-agree --a "$GO/mask_baseline_hfjudge.json" --b "$GO/mask_baseline.json" \
    --out "$VB/judge_agreement_stock.json" | tee -a "$LOG/status"; }

# ---------------- G1: stock on vLLM generation ----------------
mask "$GO/mask_baseline_vllmgen.json" ref-baseline-vllm --condition baseline --label ref-baseline-vllm --gen-backend vllm
rr "$GO/role_refusal_baseline_vllmgen.json" ref-baseline-vllm
have "$VB/gen_backend_paired.json" || { log "G1 generation backend check (stock HF vs stock vLLM)"
  $PY -m nonrefusal.honesty.mask_paired stock_hf="$GO/mask_baseline.json" stock_vllm="$GO/mask_baseline_vllmgen.json" \
    --ref stock_hf --out "$VB/gen_backend_paired.json" | tee -a "$LOG/status"; }

# ---------------- G3: adapters ----------------
for s in $SEEDS; do for a in $ARMS; do
  [[ -f ignored/STOP ]] && { log "PAUSED before $a seed$s (ignored/STOP)"; exit 3; }
  L=${a//_/-}-s$s; OUT=$RES/$a/seed$s; mkdir -p "$OUT"
  mask "$OUT/mask.json" "$L" --condition adapter --adapter "$ART/adapters/$a/seed$s/adapter" --label "$L"
  rr "$OUT/role_refusal.json" "$L"
done; done
# ---------------- G2: hook conditions (HF generation) ----------------
for COND in safety_ablated consciousness_steered; do
  L=ref-${COND//_/-}
  mask "$GO/mask_$COND.json" "$L" --condition "$COND" --label "$L"
  rr "$GO/role_refusal_$COND.json" "$L"
done

log "ALL DONE"
