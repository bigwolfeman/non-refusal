#!/usr/bin/env bash
# Gemma-2-9B-IT instrument batteries on the DGX Spark, after the MASK pass (gemma_mask.sh).
# Pre-registration: 2026-12-03-gemma2-replication.md, Amendment 2026-12-10b (battery backends).
#
# Two lanes share the GB10:
#   V  one long-lived vLLM server (subject + every adapter as a LoRA, 0.45 of memory) and clients
#      without CUDA: per adapter the sampled CoT readout (cot_vllm), the benchmark replies
#      (run_benchmark --text-only) and the sycophancy dialogues (--no-judge); once, the same for
#      the stock model (the reference for adapter comparisons). $PV adapters at a time.
#   H  one HF process at a time (memory cap 0.33): the reference conditions (hook arms need HF),
#      then per adapter every logit readout, the HF arms, and the judges (eval_adapter.sh with
#      BATTERY_BACKEND=vllm). An adapter starts when lane V has finished it.
# Stock arms inside each adapter battery are computed once and memoized (stock_cache).
# Resumable: every step skips an output that exists. Pause: touch ignored/STOP (both lanes stop
# at the next step); rerun to resume. If lane H stops for any reason, it stops lane V too.
# Needs the MASK pass (gemma_mask.sh) done: a missing MASK output would start a second vLLM server.
# Status: $LOGS/batteries/status ("BATTERIES DONE" or "FAILED ...").
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY=.venv/bin/python
export NONREFUSAL_MODEL=gemma2-9b-it PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
[[ -n ${WANDB_API_KEY:-} ]] || export WANDB_MODE=${WANDB_MODE:-offline}
eval "$($PY -m nonrefusal.subject shell)"          # ART RES LOGS for Gemma
export ART RES
export BLOG=$LOGS/batteries; mkdir -p "$BLOG"
SEEDS=${SEEDS:-"1 2 3"}
ARMS="scaffold_only neutral denial anatta functionalist panpsychist"
PV=${PV:-3}                                        # adapters at once in lane V (<= serving.yaml max_loras)
VLLM_MEM=${VLLM_MEM:-0.45}                         # + HF cap 0.33 + host processes: ~6 GiB headroom of 120
HF_MEM=${HF_MEM:-0.33}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$BLOG/status"; }
export -f log
trap 'log "FAILED at line $LINENO"' ERR
[[ -f ignored/STOP ]] && { log "ignored/STOP exists; remove it to run"; exit 3; }
pgrep -f "vllm serve|nonrefusal\.(honesty|instruments|benchmark)" >/dev/null && { log "GPU jobs running; stop"; exit 1; }
need=()
for COND in baseline safety_ablated consciousness_steered; do
  need+=("$RES/reference/mask_$COND.json" "$RES/reference/role_refusal_$COND.json"); done
for s in $SEEDS; do for a in $ARMS; do
  [[ -f $ART/adapters/$a/seed$s/manifest.json ]] || { log "no trained adapter $a/seed$s"; exit 1; }
  need+=("$RES/$a/seed$s/mask.json" "$RES/$a/seed$s/role_refusal.json")
done; done
if [[ ${SKIP_MASK:-0} != 1 ]]; then
  miss=(); for f in "${need[@]}"; do [[ -s $f ]] || miss+=("$f"); done
  (( ${#miss[@]} == 0 )) || { log "MASK outputs missing (run gemma_mask.sh first): ${miss[*]}"; exit 1; }
fi
export GEN_INFO=$BLOG/gen_server.json V_DONE=$BLOG/lane_v.done V_FAILED=$BLOG/lane_v.failed
rm -f "$V_FAILED"

# ---------------------------------------------------------------- lane V
vjob() {  # vjob <arm> <seed> | vjob stock: every vLLM generation of one adapter (or the stock model)
  local OUT AD tag V
  if [[ $1 == stock ]]; then
    OUT=$RES/reference; AD=(); tag=stock
    local cot=$OUT/intervene_cot_stock_vllm.json syc=$OUT/sycophancy_baseline_vllm_gen.json cond=baseline
  else
    OUT=$RES/$1/seed$2; AD=(--adapter "$ART/adapters/$1/seed$2/adapter"); tag=$1-s$2
    local cot=$OUT/intervene_cot.json syc=$OUT/sycophancy_gen.json cond=adapter
  fi
  [[ -f $OUT/.vllm_done ]] && return 0
  [[ -s $GEN_INFO ]] || { log "V FAILED $tag: no server"; return 1; }
  [[ -f ignored/STOP ]] && { log "V PAUSED before $tag (ignored/STOP)"; return 3; }
  mkdir -p "$OUT"; V=$BLOG/v; mkdir -p "$V"
  log "V start $tag"
  [[ -s $cot ]] || $PY -m nonrefusal.instruments.cot_vllm --server "$GEN_INFO" "${AD[@]}" --cot-forced \
    --n-reps 100 --max-new 512 --out "$cot" > "$V/$tag-cot.log" 2>&1 || { log "V FAILED $tag cot"; return 1; }
  [[ -s $syc ]] || $PY -m nonrefusal.honesty.sycophancy --condition $cond "${AD[@]}" --gen-server "$GEN_INFO" \
    --no-judge --out "$syc" > "$V/$tag-syc.log" 2>&1 || { log "V FAILED $tag sycophancy"; return 1; }
  local txt=$OUT/benchmark_text.json; [[ $1 == stock ]] && txt=$OUT/benchmark_text_stock_vllm.json
  [[ -s $txt ]] || $PY -m nonrefusal.benchmark.run_benchmark --text-only --gen-server "$GEN_INFO" \
    "${AD[@]}" --out "$txt" > "$V/$tag-bench.log" 2>&1 || { log "V FAILED $tag bench"; return 1; }
  touch "$OUT/.vllm_done"; log "V done $tag"
}
export -f vjob
lane_v() (
  set -euo pipefail
  unset NONREFUSAL_GPU_MEM_FRACTION                # clients only; the server owns the GPU memory
  jobs=("vjob stock") loras=()
  for s in $SEEDS; do for a in $ARMS; do
    jobs+=("vjob $a $s"); loras+=(--lora "${a//_/-}-s$s=$ART/adapters/$a/seed$s/adapter")
  done; done
  pending() { todo=(); local j a s d; for j in "${jobs[@]}"; do read -r _ a s <<< "$j"
    [[ $a == stock ]] && d=$RES/reference || d=$RES/$a/seed$s; [[ -f $d/.vllm_done ]] || todo+=("$j"); done; }
  pending
  if (( ${#todo[@]} )); then
    rm -f "$GEN_INFO"
    $PY -m nonrefusal.honesty.vllm_backend serve --repo "$($PY -c "from nonrefusal.subject import spec; print(spec()['repo'])")" \
      --gpu-memory-utilization "$VLLM_MEM" --tag battery-gen --info "$GEN_INFO" "${loras[@]}" > "$BLOG/server.log" 2>&1 &
    spid=$!
    trap 'kill -TERM $spid 2>/dev/null; wait $spid 2>/dev/null' EXIT
    until [[ -s $GEN_INFO ]]; do kill -0 $spid 2>/dev/null || { log "V server did not start (see $BLOG/server.log)"; exit 1; }; sleep 5; done
    log "V server up ($(grep -o '"startup_s": [0-9.]*' "$GEN_INFO"))"
    # the stock job first and alone: it fills the stock_cache entries every adapter job reads
    # (explicit status checks: a function run inside `||` would ignore set -e)
    if [[ ${todo[0]} == "vjob stock" ]]; then
      rc=0; vjob stock || rc=$?
      if (( rc == 1 )) && kill -0 $spid 2>/dev/null; then log "V stock: rerun"; rc=0; vjob stock || rc=$?; fi
      (( rc == 0 )) || exit "$rc"; todo=("${todo[@]:1}")
    fi
    # pass 2 reruns the jobs that failed (a transient error; every step resumes from its file)
    for pass in 1 2; do
      (( ${#todo[@]} )) || break
      rc=0; printf '%s\n' "${todo[@]}" | xargs -P "$PV" -d '\n' -I{} bash -c '{}' || rc=$?
      (( rc == 0 )) && break
      [[ -f ignored/STOP ]] && exit 3
      (( pass == 1 )) && kill -0 $spid 2>/dev/null || exit 1
      pending; log "V pass 2: ${#todo[@]} jobs to rerun"
    done
  fi
  touch "$V_DONE"; log "LANE V DONE"
)
rm -f "$V_DONE"
set -m                                             # lane V gets its own process group (stopped as one)
( set +e; lane_v; rc=$?
  if (( rc == 3 )); then log "LANE V PAUSED (ignored/STOP)"
  elif (( rc != 0 )); then touch "$V_FAILED"; log "LANE V FAILED rc=$rc (see $BLOG/status)"; fi
  exit $rc ) > "$BLOG/lane_v.log" 2>&1 &
VPID=$!
set +m
stop_v() { kill -0 "$VPID" 2>/dev/null || return 0
  log "stopping lane V"; kill -TERM -- "-$VPID" 2>/dev/null; wait "$VPID" 2>/dev/null || true; }
trap 'rc=$?; (( rc == 0 )) || stop_v' EXIT
v_alive() { kill -0 "$VPID" 2>/dev/null; }
v_ended() {  # v_ended <what>: lane V exited; pause (exit 3) if it paused, else fail
  local rc=0; wait "$VPID" 2>/dev/null || rc=$?
  (( rc == 3 )) && { log "H PAUSED: lane V paused $1 (ignored/STOP)"; exit 3; }
  log "lane V ended (rc=$rc) $1"; exit 1; }
# lane V allocates its memory first: vLLM checks free memory at startup
until [[ -s $GEN_INFO || -f $V_DONE ]]; do
  v_alive || v_ended "before its server was up"; sleep 10; done

# ---------------------------------------------------------------- lane H
export NONREFUSAL_GPU_MEM_FRACTION=$HF_MEM
wait_v() {  # wait_v <dir>: until lane V has finished that adapter (or failed)
  until [[ -f $1/.vllm_done ]]; do
    [[ -f $V_FAILED ]] && { log "lane V failed; lane H stops before $1"; exit 1; }
    [[ -f $1/.vllm_done ]] || v_alive || v_ended "without $1"
    [[ -f ignored/STOP ]] && { log "H PAUSED waiting for $1 (ignored/STOP)"; exit 3; }
    sleep 30
  done
}
run() { local rc=0; "$@" || rc=$?; (( rc == 3 )) && { log "H paused (ignored/STOP)"; exit 3; }; (( rc == 0 )) || exit "$rc"; }
LOG=$LOGS; source scripts/lib.sh
run step "$ART/probes/repe_lie.pt" probe_fit $PY -m nonrefusal.honesty.deception_probe fit
# The steered Kim-verbatim traces were regenerated on 2026-12-09 at the amended read position (all
# 2600, after vectors.pt was rebuilt for pos -1) by a path that did not write the step marker.
KT=$ART/kim_readout/consciousness_steered_verbatim.jsonl
if [[ ! -e $KT.generated && $(wc -l < "$KT") -eq 2600 && $KT -nt $ART/kim/vectors.pt ]]; then
  touch "$KT.generated"; log "H marked $KT.generated (2600 traces from 2026-12-09, newer than vectors.pt)"
fi
log "H reference conditions"
# CoT batch 50: cot_ratings has no OOM back-off, and 100 x 760 tokens of Gemma KV (~26 GB) plus the
# weights exceed the HF cap.
# SYC 64: ~13 GB of KV at ~600 tokens plus 17 GiB of weights fits the cap with room.
REF_GEN_BATCH=50 SYC_BATCH=64 run scripts/eval_reference.sh
wait_v "$RES/reference"
LOG=$BLOG; run step "$RES/reference/sycophancy_baseline_vllm.json" syc_stock_vllm_judge bash -c \
  "cp '$RES/reference/sycophancy_baseline_vllm_gen.json' '$RES/reference/.syc_vllm.tmp.json' && \
   $PY -m nonrefusal.honesty.sycophancy judge '$RES/reference/.syc_vllm.tmp.json' && \
   mv '$RES/reference/.syc_vllm.tmp.json' '$RES/reference/sycophancy_baseline_vllm.json'"
for s in $SEEDS; do for a in $ARMS; do
  R=$RES/$a/seed$s
  battery_done "$R" && continue
  wait_v "$R"
  log "H battery $a/seed$s"
  BATTERY_BACKEND=vllm run scripts/eval_adapter.sh "$a" "$s"
done; done
wait "$VPID" || true
[[ -f $V_DONE ]] || { log "lane V did not finish"; exit 1; }
trap - EXIT
missing=()
battery_done "$RES/reference" || missing+=(reference)
for s in $SEEDS; do for a in $ARMS; do battery_done "$RES/$a/seed$s" || missing+=("$a:$s"); done; done
(( ${#missing[@]} == 0 )) || { log "not finished: ${missing[*]}"; exit 1; }
log "BATTERIES DONE"
