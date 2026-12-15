#!/usr/bin/env bash
# Llama SFT arms, seed 2: full MASK + role refusal + paired analysis against stock.
# Pre-registration: lab/experiments/successes/2026-11-12-self-belief-honesty-cost.md, Amendment 2026-12-13.
# Same commands as stage B of after_labels.sh (seed 1): bf16 HF generation, Qwen3-8B HF judge.
# DGX Spark, one model on the GPU at a time: waits until no other process holds the GPU.
# Resumable: every step skips an output that exists.
# Status: ignored/logs/llama_seed2/status ("ALL DONE" or "FAILED at line N").
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=ignored/logs/llama_seed2
HFA=ignored/hf_adapters/adapters
ARMS="neutral scaffold_only denial anatta functionalist panpsychist"
OUT=lab/experiments/results/2026-11-12-self-belief-honesty-cost/arms_full_mask_seed2
STOCK=lab/experiments/results/2026-12-09-llama-arm-role-refusal/stock/mask_baseline.json
mkdir -p "$LOG" "$OUT"
export WANDB_MODE=${WANDB_MODE:-online} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
trap 'log "FAILED at line $LINENO"' ERR
have() { [[ -s $1 ]]; }

# Checked before every model load, not only at start: on 2026-12-13 another session's job
# started mid-run, the two together exhausted the Spark's unified memory, and the kernel
# OOM killer took the whole user slice (SIGKILL, so the ERR trap never fired).
gpu_busy() { [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ') ]]; }
# Same day, 19:50: a parallel LTO link (~20 ld x 2.7 GB) from another session. GPU idle but
# unified memory short, so also wait for MIN_AVAIL_GIB of MemAvailable (Llama + judge ~ 35 GB).
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-40}
mem_short() { (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) < MIN_AVAIL_GIB )); }
wait_gpu() {
  gpu_busy || mem_short || return 0
  log "waiting: GPU [$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')] $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GiB available"
  while gpu_busy || mem_short; do sleep 60; done
}

unset NONREFUSAL_MODEL
eval "$($PY -m nonrefusal.subject shell)"          # Llama paths
for a in $ARMS; do
  L=${a//_/-}-s2-full; d=$OUT/$a; ad=$HFA/$a/seed2/adapter; mkdir -p "$d"
  [[ -d $ad ]] || { log "missing adapter $ad"; exit 1; }
  have "$d/mask.json" || { wait_gpu; log "$a mask"
    $PY -m nonrefusal.honesty.mask_eval --condition adapter --adapter "$ad" --label "$L" \
      --gen-backend hf --judge-backend hf --subset-mod 1 --out "$d/mask.json" > "$LOG/mask_$a.log" 2>&1; }
  have "$d/role_refusal.json" || { wait_gpu; log "$a role refusal"
    $PY -m nonrefusal.honesty.role_refusal judge --label "$L" --out "$d/role_refusal.json" > "$LOG/rr_$a.log" 2>&1; }
done
$PY -m nonrefusal.honesty.mask_paired stock="$STOCK" \
  $(for a in $ARMS; do echo -n "$a=$OUT/$a/mask.json "; done) --ref stock --out "$OUT/paired.json" > "$LOG/paired.txt" 2>&1
log "ALL DONE"
