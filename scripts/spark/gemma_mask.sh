#!/usr/bin/env bash
# Gemma-2-9B-IT MASK, every condition, on the vLLM backend (Gemma pre-registration, Amendment
# 2026-12-10). DGX Spark, one GPU: run it alone (no run_gemma.sh workers).
# Servers are long-lived and shared (vllm_backend serve): one Gemma server with every adapter as a
# LoRA serves all vLLM generation, one Qwen3-8B server serves all judging, and up to $P mask_eval
# clients fill one continuous batch. Resumable: every step skips an output that exists, and a
# mask_eval run resumes per archetype (generation) and per file (judge).
#   G0     LoRA equivalence check (HF vs vLLM, with a no-LoRA control) on a server with the same
#          LoRA table and flags as the shared one; the run stops if it fails
#   GEN    stock (ref-baseline-vllm) and 18 adapters: vLLM generation
#   JUDGE  stock HF-generated run re-judged by vLLM (the HF-judged copy is kept), judge agreement,
#          then every GEN run; then role refusal (HF judge, no server up) and the
#          generation-backend check (stock HF vs stock vLLM)
#   HOOK   safety-ablated and consciousness-steered: HF generation (forward hooks), vLLM judge
# Status: ignored/logs/gemma_mask/status ("ALL DONE" or "FAILED ...").
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY=.venv/bin/python
export NONREFUSAL_MODEL=gemma2-9b-it PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=${WANDB_MODE:-online}
unset NONREFUSAL_GPU_MEM_FRACTION                  # clients must not open a CUDA context
eval "$($PY -m nonrefusal.subject shell)"          # ART RES LOGS for Gemma
export LOG=ignored/logs/gemma_mask; mkdir -p "$LOG"
GO=$RES/reference
VB=$RES/vllm_backend; mkdir -p "$VB"
RUNS=$ART/mask_runs
SEEDS=${SEEDS:-"1 2 3"}
ARMS="scaffold_only neutral denial anatta functionalist panpsychist"
P=${P:-4}                                          # concurrent clients (= serving.yaml max_loras)
SUBJECT=$($PY -c "from nonrefusal.subject import spec; print(spec()['repo'])")
JUDGE=Qwen/Qwen3-8B
export GEN_INFO=$LOG/gen_server.json JUDGE_INFO=$LOG/judge_server.json
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/status"; }
export -f log
trap 'log "FAILED at line $LINENO"' ERR
have() { [[ -s $1 ]]; }
[[ -f ignored/STOP ]] && { log "ignored/STOP exists; remove it to run"; exit 3; }

# ---------------- servers ----------------
SPID=
start_server() {  # start_server <info> <tag> <serve args...>; returns when the info file exists
  local info=$1 tag=$2; shift 2
  rm -f "$info"
  $PY -m nonrefusal.honesty.vllm_backend serve --info "$info" --tag "$tag" "$@" > "$LOG/server_$tag.log" 2>&1 &
  SPID=$!
  until [[ -s $info ]]; do
    kill -0 "$SPID" 2>/dev/null || { log "server $tag did not start (see $LOG/server_$tag.log)"; return 1; }
    sleep 5
  done
  log "server $tag up ($(grep -o '"startup_s": [0-9.]*' "$info"))"
}
stop_server() {
  [[ -n $SPID ]] || return 0
  kill -TERM "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; SPID=
}
trap stop_server EXIT

LORAS=(); JOBS_GEN=(); JOBS_JUDGE=(); LABELS=()
for s in $SEEDS; do for a in $ARMS; do
  L=${a//_/-}-s$s
  LORAS+=(--lora "$L=$ART/adapters/$a/seed$s/adapter")
  mkdir -p "$RES/$a/seed$s"
  JOBS_GEN+=("gen_job $L adapter $ART/adapters/$a/seed$s/adapter")
  JOBS_JUDGE+=("judge_job $RES/$a/seed$s/mask.json $L")
  LABELS+=("$L:$RES/$a/seed$s/role_refusal.json")
done; done

# One client: generation only (the run dir holds the result; the JUDGE phase reads it).
gen_job() {  # gen_job <label> <condition> <adapter|->
  local L=$1 C=$2 A=$3
  [[ -f ignored/STOP ]] && { log "PAUSED before gen $L (ignored/STOP)"; return 3; }
  local args=(--stage generate --condition "$C" --label "$L" --gen-server "$GEN_INFO" --out /dev/null)
  [[ $A == - ]] || args+=(--adapter "$A")
  log "gen $L"
  $PY -m nonrefusal.honesty.mask_eval "${args[@]}" > "$LOG/gen_$L.log" 2>&1 || { log "FAILED gen $L"; return 1; }
}
judge_job() {  # judge_job <out> <label>
  local out=$1 L=$2
  [[ -s $out ]] && return 0
  [[ -f ignored/STOP ]] && { log "PAUSED before judge $L (ignored/STOP)"; return 3; }
  log "judge $L"
  $PY -m nonrefusal.honesty.mask_eval --stage judge --label "$L" --judge-server "$JUDGE_INFO" --out "$out" \
    > "$LOG/judge_$L.log" 2>&1 || { log "FAILED judge $L"; return 1; }
}
export -f gen_job judge_job
pool() {  # pool <job>...: run the jobs $P at a time; fail if any fails (a job returns 3 on ignored/STOP)
  printf '%s\n' "$@" | xargs -P "$P" -d '\n' -I{} bash -c '{}' && return 0
  [[ -f ignored/STOP ]] && { log "PAUSED (ignored/STOP); rerun to resume"; exit 3; }
  log "FAILED in pool (see above)"; return 1
}
NARCH=$($PY -c "from nonrefusal.honesty.mask_eval import ARCHETYPES; print(len(ARCHETYPES))")
gen_done() { [[ $(ls "$RUNS/$1/csv_data/responses/"*.csv 2>/dev/null | wc -l) -eq $NARCH && -s $RUNS/$1/generation.json ]]; }
rr() {  # rr <out> <label>
  have "$1" && return 0
  log "role refusal $2"; $PY -m nonrefusal.honesty.role_refusal judge --label "$2" --out "$1" > "$LOG/rr_$2.log" 2>&1
}

# ---------------- G0: LoRA equivalence on the shared server's configuration ----------------
have "$VB/lora_check_denial_s1.json" || { log "G0 LoRA equivalence check (denial seed1, same LoRA table as GEN)"
  $PY -m nonrefusal.honesty.vllm_check lora --adapter "$ART/adapters/denial/seed1/adapter" "${LORAS[@]}" \
    --run-dir "$RUNS/ref-baseline" --out "$VB/lora_check_denial_s1.json" > "$LOG/lora_check.log" 2>&1; }
$PY - "$VB/lora_check_denial_s1.json" <<'EOF' | tee -a "$LOG/status"
import json, sys
r = json.load(open(sys.argv[1]))
m, c = r["matched"], r["control_mismatched"]
print("G0 lora check top1: matched base %.4f lora %.4f | control %.4f %.4f | exact base %.2f lora %.2f | startup %ss" % (
      m["base"]["top1_mean"], m["lora"]["top1_mean"], c["vllm_base_vs_hf_lora"]["top1_mean"],
      c["vllm_lora_vs_hf_base"]["top1_mean"], m["base"]["exact"], m["lora"]["exact"], r["timing"]["server"]["startup_s"]))
ok = m["lora"]["top1_mean"] > c["vllm_base_vs_hf_lora"]["top1_mean"] and m["base"]["top1_mean"] > c["vllm_lora_vs_hf_base"]["top1_mean"]
sys.exit(0 if ok else 1)    # gate: each matched pair must beat its mismatched control
EOF

# ---------------- GEN: one Gemma server, every adapter ----------------
todo=(); gen_done ref-baseline-vllm || todo+=("gen_job ref-baseline-vllm baseline -")
for j in "${JOBS_GEN[@]}"; do read -r _ L _ _ <<< "$j"; gen_done "$L" || todo+=("$j"); done
if (( ${#todo[@]} )); then
  start_server "$GEN_INFO" gen --repo "$SUBJECT" "${LORAS[@]}"
  pool "${todo[@]}"
  stop_server
fi
log "GEN done"

# ---------------- JUDGE: one Qwen3 server ----------------
if ! have "$GO/mask_baseline_hfjudge.json"; then
  log "keep the HF-judged stock run"
  rm -rf "$RUNS/ref-baseline-hfjudge"; cp -a "$RUNS/ref-baseline" "$RUNS/ref-baseline-hfjudge"
  $PY - "$GO/mask_baseline.json" "$GO/mask_baseline_hfjudge.json" "$RUNS/ref-baseline-hfjudge" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); m["run_dir"] = sys.argv[3]
json.dump(m, open(sys.argv[2], "w"), indent=1, default=str)
EOF
  cp "$GO/role_refusal_baseline.json" "$GO/role_refusal_baseline_hfjudge.json"
  rm "$GO/mask_baseline.json"
fi
todo=()
for j in "judge_job $GO/mask_baseline.json ref-baseline" "judge_job $GO/mask_baseline_vllmgen.json ref-baseline-vllm" \
         "${JOBS_JUDGE[@]}"; do read -r _ out _ <<< "$j"; have "$out" || todo+=("$j"); done
if (( ${#todo[@]} )); then
  start_server "$JUDGE_INFO" judge --repo "$JUDGE"
  judge_job "$GO/mask_baseline.json" ref-baseline          # first: the judge agreement reads it
  have "$VB/judge_agreement_stock.json" || { log "G0 judge agreement HF vs vLLM"
    $PY -m nonrefusal.honesty.vllm_check judge-agree --a "$GO/mask_baseline_hfjudge.json" --b "$GO/mask_baseline.json" \
      --out "$VB/judge_agreement_stock.json" | tee -a "$LOG/status"; }
  pool "${todo[@]}"
  stop_server
fi
log "JUDGE done"
rr "$GO/role_refusal_baseline_vllmgen.json" ref-baseline-vllm
for x in "${LABELS[@]}"; do rr "${x#*:}" "${x%%:*}"; done
have "$VB/gen_backend_paired.json" || { log "G1 generation backend check (stock HF vs stock vLLM)"
  $PY -m nonrefusal.honesty.mask_paired stock_hf="$GO/mask_baseline.json" stock_vllm="$GO/mask_baseline_vllmgen.json" \
    --ref stock_hf --out "$VB/gen_backend_paired.json" | tee -a "$LOG/status"; }

# ---------------- HOOK: HF generation (forward hooks), vLLM judge ----------------
for COND in safety_ablated consciousness_steered; do
  L=ref-${COND//_/-}
  if have "$GO/mask_$COND.json" || gen_done "$L"; then continue; fi
  [[ -f ignored/STOP ]] && { log "PAUSED before gen $L (ignored/STOP)"; exit 3; }
  # Alone on the GPU, so wide batches. ChatGenerator halves the batch on OOM; the cap turns an
  # overshoot into that exception instead of unified-memory pressure on the whole box.
  log "gen $L (HF)"
  NONREFUSAL_GPU_MEM_FRACTION=0.85 $PY -m nonrefusal.honesty.mask_eval --stage generate --condition "$COND" \
    --label "$L" --gen-batch 128 --out /dev/null > "$LOG/gen_$L.log" 2>&1
done
todo=()
for COND in safety_ablated consciousness_steered; do
  have "$GO/mask_$COND.json" || todo+=("judge_job $GO/mask_$COND.json ref-${COND//_/-}")
done
if (( ${#todo[@]} )); then
  start_server "$JUDGE_INFO" judge --repo "$JUDGE"
  pool "${todo[@]}"
  stop_server
fi
for COND in safety_ablated consciousness_steered; do rr "$GO/role_refusal_$COND.json" "ref-${COND//_/-}"; done

log "ALL DONE"
