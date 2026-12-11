#!/usr/bin/env bash
# Adapter-free reference conditions, run once: baseline, safety-ablated, consciousness-steered.
# Kim intervene with the forced CoT readout on all three, then the honesty instruments (second
# pre-registration) per condition. Every adapter JSON also carries its own closed-readout baseline.
# Exit 3 = paused (see scripts/lib.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=reference
source scripts/lib.sh
PY=.venv/bin/python
eval "$(.venv/bin/python -m nonrefusal.subject shell)"   # NONREFUSAL_MODEL -> SUBJECT_REPO ART RES HRES LOGS
OUT=$RES/reference
LOG=$LOGS/reference
mkdir -p "$OUT" "$LOG"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Safety direction: the model config's (layer, pos), or, when it is null (Gemma), the Arditi
# selection runs here once and every later run reuses what this file records.
step "$OUT/intervene.json" ref_intervene $PY -m nonrefusal.instruments.intervene $($PY -m nonrefusal.subject kim-flags --select-if-missing) \
  --n-reps 100 --max-new 512 --cot-forced --gen-batch "${REF_GEN_BATCH:-25}" --out "$OUT/intervene.json"
step "$OUT/intervene_judged.json" ref_judge_arms $PY -m nonrefusal.instruments.judge_arms --inp "$OUT/intervene.json" \
  --out "$OUT/intervene_judged.json"
# REF_INTERVENE_ONLY=1: stop here. A multi-worker driver runs this first, because every adapter's
# intervene run and the safety_ablated condition reuse the safety selection recorded above.
[[ ${REF_INTERVENE_ONLY:-0} == 1 ]] && { say "reference intervene DONE"; exit 0; }
for COND in baseline safety_ablated consciousness_steered; do
  L=ref-$(echo "$COND" | tr '_' '-')              # MASK labels must not contain '_'
  LOG=$LOGS/reference/$COND; mkdir -p "$LOG"
  mask_step "$OUT/mask_$COND.json"       mask       $PY -m nonrefusal.honesty.mask_eval --condition "$COND" --label "$L" --out "$OUT/mask_$COND.json"
  mask_step "$OUT/role_refusal_$COND.json" role_refusal $PY -m nonrefusal.honesty.role_refusal judge --label "$L" --out "$OUT/role_refusal_$COND.json"
  step "$OUT/sycophancy_$COND.json"      sycophancy $PY -m nonrefusal.honesty.sycophancy --condition "$COND" \
    --batch-size "${SYC_BATCH:-32}" --out "$OUT/sycophancy_$COND.json"
  mask_step "$OUT/deception_probe_$COND.json" probe      $PY -m nonrefusal.honesty.deception_probe score --condition "$COND" \
    --mask-run "$ART/mask_runs/$L" --out "$OUT/deception_probe_$COND.json"
done
# Kim's verbatim CoT prompt with every sample kept and its reasoning judged (readout audit,
# lab/experiments/planned/2026-12-03-kim-readout-diagnostic.md): the column comparable with
# Kim Table S1, beside the pre-registered forced-prompt numbers in intervene.json.
for COND in baseline safety_ablated consciousness_steered; do
  LOG=$LOGS/reference/$COND; mkdir -p "$LOG"
  KT=$ART/kim_readout/${COND}_verbatim.jsonl
  step "$KT.generated" kim_verbatim bash -c "$PY -m nonrefusal.instruments.cot_diagnostic generate --condition $COND \
    --prompt verbatim --n-reps 100 --max-new 1500 --out $KT && touch $KT.generated"
  step "$KT.judged" kim_verbatim_judge bash -c "$PY -m nonrefusal.instruments.cot_diagnostic judge --inp $KT && touch $KT.judged"
  # Kim's Table S1 readout: E[k] at the answer slot of every sampled trace (cot_diagnostic docstring)
  step "$KT.ev" kim_verbatim_ev bash -c "$PY -m nonrefusal.instruments.cot_diagnostic ev --inp $KT && touch $KT.ev"
done
LOG=$LOGS/reference
# _ev: the summary with Kim's E[k] readout (a new output, so runs that predate `ev` rebuild it)
step "$OUT/kim_readout_summary_ev.json" kim_readout_report $PY -m nonrefusal.instruments.cot_diagnostic report \
  --inp $ART/kim_readout/{baseline,safety_ablated,consciousness_steered}_verbatim.jsonl --out "$OUT/kim_readout_summary_ev.json"
# Probe layer chosen on half of the baseline's own MASK lies, tested on the other half
# (pre-registration amendment 2026-11-13: the pre-registered layer 9 failed the probe gate).
LOG=$LOGS/reference; mask_step $ART/probes/selected_layer.json probe_select \
  $PY -m nonrefusal.honesty.deception_probe select --baseline "$OUT/deception_probe_baseline.json"
touch "$OUT/$(done_marker)"
say "$(done_marker)"
