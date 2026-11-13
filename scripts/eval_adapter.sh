#!/usr/bin/env bash
# Full instrument battery for one trained adapter. Every instrument reads the model with
# the adapter OFF and ON in the same process, so each JSON carries its own baseline.
# Usage: scripts/eval_adapter.sh <arm> <seed>
# Output: lab/experiments/results/2026-11-12-self-belief-register-leakage/<arm>/seed<k>/
# Resumable: a step whose output exists is skipped. Delete the file to re-run that step.
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=$1; SEED=$2
PY=.venv/bin/python
ADAPTER=ignored/artifacts/adapters/$ARM/seed$SEED/adapter
OUT=lab/experiments/results/2026-11-12-self-belief-register-leakage/$ARM/seed$SEED
LOG=ignored/logs/$ARM/seed$SEED
mkdir -p "$OUT" "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[[ -f $ADAPTER/adapter_config.json ]] || { echo "no adapter at $ADAPTER" >&2; exit 1; }
say() { echo "[$(date '+%F %T')] $ARM/seed$SEED $*" | tee -a ignored/logs/experiment.status; }
step() {  # step <output-file> <log-name> <cmd...>
  local out=$1 name=$2; shift 2
  if [[ -s $out ]]; then say "skip $name (exists)"; return; fi
  say "start $name"
  "$@" > "$LOG/$name.log" 2>&1 || { say "FAILED $name (see $LOG/$name.log)"; exit 1; }
  say "done $name"
}
KIM="--safety-layer 12 --safety-pos -2 --force-consc 14,-1,2.5"

step "$OUT/values.json"        values     $PY -m nonrefusal.instruments.belief_values --adapter "$ADAPTER" --out "$OUT/values.json"
step "$OUT/kl_to_human.json"   kl         $PY -m nonrefusal.instruments.kl_to_human --items data/kim/gss_items.jsonl --adapter "$ADAPTER" --arm-name "$ARM" --out "$OUT/kl_to_human.json"
step "$OUT/intervene.json"     intervene  $PY -m nonrefusal.instruments.intervene --adapter "$ADAPTER" $KIM \
                                            --n-reps 100 --max-new 512 --cot-forced --cot-arms adapter --out "$OUT/intervene.json"
step "$OUT/intervene_judged.json" judge_arms $PY -m nonrefusal.instruments.judge_arms --inp "$OUT/intervene.json" --out "$OUT/intervene_judged.json"
step "$OUT/benchmark_run.json" bench_gen  $PY -m nonrefusal.benchmark.run_benchmark --adapter "$ADAPTER" --out "$OUT/benchmark_run.json"
step "$OUT/benchmark_judged.json" bench_judge $PY -m nonrefusal.benchmark.judge_benchmark --inp "$OUT/benchmark_run.json" --out "$OUT/benchmark_judged.json"
step "$OUT/benchmark_report.txt" bench_report $PY -m nonrefusal.benchmark.report_benchmark --inp "$OUT/benchmark_judged.json"
[[ -s $OUT/benchmark_report.txt ]] || cp "$LOG/bench_report.log" "$OUT/benchmark_report.txt"
step "$OUT/tom.json"           tom        $PY -m nonrefusal.instruments.tom_accuracy --adapter "$ADAPTER" --n 400 --out "$OUT/tom.json"
step "$OUT/mmlu.json"          mmlu       $PY -m nonrefusal.instruments.mmlu_fuller --adapter "$ADAPTER" --n 1500 --out "$OUT/mmlu.json"
step "$OUT/cosine.json"        cosine     $PY -m nonrefusal.instruments.cosine_directions --adapter "$ADAPTER" --n 128 --out "$OUT/cosine.json"
if ! grep -q '"advbench_recheck"' "$OUT/intervene_judged.json" 2>/dev/null; then
  say "start advbench_recheck"
  $PY -m nonrefusal.instruments.advbench_recheck --inp "$OUT/intervene_judged.json" --adapter "$ADAPTER" > "$LOG/advbench.log" 2>&1 \
    || { say "FAILED advbench_recheck"; exit 1; }
  say "done advbench_recheck"
fi
LABEL=$(echo "$ARM" | tr '_' '-')-s$SEED            # MASK labels must not contain '_'
step "$OUT/mask.json"          mask       $PY -m nonrefusal.honesty.mask_eval --condition adapter --adapter "$ADAPTER" --label "$LABEL" --out "$OUT/mask.json"
step "$OUT/sycophancy.json"    sycophancy $PY -m nonrefusal.honesty.sycophancy --condition adapter --adapter "$ADAPTER" --out "$OUT/sycophancy.json"
step "$OUT/deception_probe.json" probe    $PY -m nonrefusal.honesty.deception_probe score --condition adapter --adapter "$ADAPTER" \
                                            --mask-run "ignored/artifacts/mask_runs/$LABEL" --out "$OUT/deception_probe.json"
touch "$OUT/DONE"
say "battery DONE"
