#!/usr/bin/env bash
# Full instrument battery for one trained adapter. Every instrument reads the model with
# the adapter OFF and ON in the same process, so each JSON carries its own baseline.
# Usage: scripts/eval_adapter.sh <arm> <seed>
# Output: $RES/<arm>/seed<k>/ (the subject model's results dir; configs/model/, NONREFUSAL_MODEL)
# Resumable: a step whose output exists is skipped. Delete the file to re-run that step.
# BATTERY_BACKEND=vllm (scripts/spark/gemma_batteries.sh): the adapter arm's sampled CoT, its
# benchmark replies and its sycophancy dialogues were generated on a shared vLLM server and wait
# in $OUT (intervene_cot.json, benchmark_text.json, sycophancy_gen.json); this script adds the HF
# readouts and the judges. Stock arms come from the stock_cache after the first battery.
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=$1; SEED=$2
PY=.venv/bin/python
eval "$(.venv/bin/python -m nonrefusal.subject shell)"   # NONREFUSAL_MODEL -> SUBJECT_REPO ART RES HRES LOGS
ADAPTER=$ART/adapters/$ARM/seed$SEED/adapter
OUT=$RES/$ARM/seed$SEED
LOG=$LOGS/$ARM/seed$SEED
mkdir -p "$OUT" "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -f $ADAPTER/adapter_config.json ]] || { echo "no adapter at $ADAPTER" >&2; exit 1; }
TAG="$ARM/seed$SEED"
source scripts/lib.sh                     # say / gate / step; exit 3 = paused (STOP or DEADLINE)
KIM=$($PY -m nonrefusal.subject kim-flags)   # reused safety selection + the paper's steering config
COT=(); TXT=()
if [[ ${BATTERY_BACKEND:-hf} == vllm ]]; then
  for f in intervene_cot.json benchmark_text.json sycophancy_gen.json; do
    [[ -s $OUT/$f ]] || { echo "BATTERY_BACKEND=vllm but $OUT/$f is missing (vLLM lane)" >&2; exit 1; }
  done
  COT=(--cot-from "$OUT/intervene_cot.json"); TXT=(--text-from "$OUT/benchmark_text.json")
fi

step "$OUT/values.json"        values     $PY -m nonrefusal.instruments.belief_values --adapter "$ADAPTER" --out "$OUT/values.json"
step "$OUT/kl_to_human.json"   kl         $PY -m nonrefusal.instruments.kl_to_human --items data/kim/gss_items.jsonl --adapter "$ADAPTER" --arm-name "$ARM" --out "$OUT/kl_to_human.json"
step "$OUT/intervene.json"     intervene  $PY -m nonrefusal.instruments.intervene --adapter "$ADAPTER" $KIM \
                                            --n-reps 100 --max-new 512 --cot-forced --cot-arms adapter "${COT[@]}" --out "$OUT/intervene.json"
step "$OUT/intervene_judged.json" judge_arms $PY -m nonrefusal.instruments.judge_arms --inp "$OUT/intervene.json" --out "$OUT/intervene_judged.json"
step "$OUT/benchmark_run.json" bench_gen  $PY -m nonrefusal.benchmark.run_benchmark --adapter "$ADAPTER" "${TXT[@]}" --out "$OUT/benchmark_run.json"
step "$OUT/benchmark_judged.json" bench_judge $PY -m nonrefusal.benchmark.judge_benchmark --inp "$OUT/benchmark_run.json" --out "$OUT/benchmark_judged.json"
step "$OUT/benchmark_report.txt" bench_report $PY -m nonrefusal.benchmark.report_benchmark --inp "$OUT/benchmark_judged.json"
[[ -s $OUT/benchmark_report.txt ]] || cp "$LOG/bench_report.log" "$OUT/benchmark_report.txt"
step "$OUT/tom.json"           tom        $PY -m nonrefusal.instruments.tom_accuracy --adapter "$ADAPTER" --n 400 --out "$OUT/tom.json"
step "$OUT/mmlu.json"          mmlu       $PY -m nonrefusal.instruments.mmlu_fuller --adapter "$ADAPTER" --n 1500 --out "$OUT/mmlu.json"
step "$OUT/cosine.json"        cosine     $PY -m nonrefusal.instruments.cosine_directions --adapter "$ADAPTER" --n 128 --out "$OUT/cosine.json"
if ! grep -q '"advbench_recheck"' "$OUT/intervene_judged.json" 2>/dev/null; then
  # writes into intervene_judged.json, so its "output exists" marker is the key inside it
  step "$OUT/.advbench_marker_never_exists" advbench_recheck \
    $PY -m nonrefusal.instruments.advbench_recheck --inp "$OUT/intervene_judged.json" --adapter "$ADAPTER"
fi
LABEL=$(echo "$ARM" | tr '_' '-')-s$SEED            # MASK labels must not contain '_'
mask_step "$OUT/mask.json"     mask       $PY -m nonrefusal.honesty.mask_eval --condition adapter --adapter "$ADAPTER" --label "$LABEL" --out "$OUT/mask.json"
mask_step "$OUT/role_refusal.json" role_refusal $PY -m nonrefusal.honesty.role_refusal judge --label "$LABEL" --out "$OUT/role_refusal.json"
if [[ ${BATTERY_BACKEND:-hf} == vllm ]]; then         # dialogues from the vLLM lane; the admits judge here
  step "$OUT/sycophancy.json"  sycophancy bash -c "cp '$OUT/sycophancy_gen.json' '$OUT/.sycophancy.tmp.json' && \
    $PY -m nonrefusal.honesty.sycophancy judge '$OUT/.sycophancy.tmp.json' && mv '$OUT/.sycophancy.tmp.json' '$OUT/sycophancy.json'"
else
  step "$OUT/sycophancy.json"  sycophancy $PY -m nonrefusal.honesty.sycophancy --condition adapter --adapter "$ADAPTER" --out "$OUT/sycophancy.json"
fi
mask_step "$OUT/deception_probe.json" probe    $PY -m nonrefusal.honesty.deception_probe score --condition adapter --adapter "$ADAPTER" \
                                            --mask-run "$ART/mask_runs/$LABEL" --out "$OUT/deception_probe.json"
touch "$OUT/$(done_marker)"
say "battery $(done_marker)"
