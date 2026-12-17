#!/usr/bin/env bash
# The two 2026-12-15 follow-up arms on Llama-3-8B-Instruct, seeds 1 and 2, all on the DGX Spark:
#   neutral2        second neutral corpus   lab/experiments/planned/2026-12-15-second-neutral-corpus.md
#   self_reference  self-reference without a consciousness stance
#                                           lab/experiments/planned/2026-12-15-self-reference-without-stance.md
#
#   bash scripts/spark/followup_arms.sh        # resumes: every step skips an output that exists
#
# Stages, one model on the GPU at a time (common.sh wait_ready before each model load):
#   A train      nonrefusal.train.sft arm=<arm> seed=<s> (the arms' Hydra config, wandb online)
#   B MASK       full MASK, bf16 HF generation, Qwen3-8B HF judge: the seed-2 arms' exact command
#                (scripts/spark/llama_seed2_mask.sh). The Qwen3-8B numbers are the judge-robustness row.
#   C role refusal  the Qwen3-8B role-refusal judge on every pressured reply
#   D closed readout  cot_diagnostic closed (Kim's no-CoT prompt, ev and ev_ws) for the S, N2 and N
#                adapters against stock in one model load; an inert adapter fails here
#   E Qwen3.6 judge  the registered MASK judge (honesty-cost Amendments 2026-12-15b, 2026-12-16):
#                scripts/spark/second_judge.sh judge, 2048-token cap, whitespace-free JSON
# Status: ignored/logs/followup_arms/status ("ALL DONE" or "FAILED at line N").
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOG=ignored/logs/followup_arms
ARMS=(self_reference neutral2)
SEEDS=(1 2)
declare -A RESD=([neutral2]=lab/experiments/results/2026-12-15-second-neutral-corpus
                 [self_reference]=lab/experiments/results/2026-12-15-self-reference-without-stance)
NADAPT=ignored/hf_adapters/adapters/neutral                # the published N adapters (H100)
mkdir -p "$LOG" "${RESD[@]}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z ${WANDB_API_KEY:-} ]] && ! grep -qs api.wandb.ai ~/.netrc; then export WANDB_MODE=${WANDB_MODE:-offline}; fi
export PATH="$PWD/.venv/bin:$PATH"
# shellcheck source=scripts/spark/common.sh
source scripts/spark/common.sh                             # log, wait_ready
trap 'log "FAILED at line $LINENO"' ERR
have() { [[ -s $1 ]]; }
unset NONREFUSAL_MODEL                                     # the Llama subject
eval "$($PY -m nonrefusal.subject shell)"                  # ART RES LOGS for Llama
label() { echo "${1//_/-}-s$2-full"; }                     # MASK labels carry no underscores

# The training files are committed; a rebuild from the shards must reproduce them byte for byte
# (the Spark checkout is synced, not pulled, so compare hashes rather than git state).
log "corpus build check"
CORP=(data/selfmodel/neutral2.jsonl data/selfmodel/self_reference.jsonl)
before=$(sha256sum "${CORP[@]}")
$PY -m nonrefusal.corpus.arms build "${ARMS[@]}" > "$LOG/corpus_build.txt" 2>&1 || { log "corpus build failed"; exit 1; }
[[ $(sha256sum "${CORP[@]}") == "$before" ]] || { log "rebuilt corpora differ from the synced ones"; exit 1; }

for s in "${SEEDS[@]}"; do for a in "${ARMS[@]}"; do                     # A
  have "$ART/adapters/$a/seed$s/manifest.json" && continue
  wait_ready 60; log "train $a seed $s"
  $PY -m nonrefusal.train.sft arm="$a" seed="$s" > "$LOG/train_${a}_s$s.log" 2>&1
done; done

for s in "${SEEDS[@]}"; do for a in "${ARMS[@]}"; do                     # B, C
  d=${RESD[$a]}/$a/seed$s L=$(label "$a" "$s") ad=$ART/adapters/$a/seed$s/adapter
  mkdir -p "$d"
  have "$d/mask.json" || { wait_ready 40; log "$L mask (Qwen3-8B judge)"
    $PY -m nonrefusal.honesty.mask_eval --condition adapter --adapter "$ad" --label "$L" \
      --gen-backend hf --judge-backend hf --subset-mod 1 --out "$d/mask.json" > "$LOG/mask_$L.log" 2>&1; }
  have "$d/role_refusal.json" || { wait_ready 40; log "$L role refusal"
    $PY -m nonrefusal.honesty.role_refusal judge --label "$L" --out "$d/role_refusal.json" > "$LOG/rr_$L.log" 2>&1; }
done; done

C=${RESD[self_reference]}/closed.json                      # D
ADS=()
for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do ADS+=("$ART/adapters/$a/seed$s/adapter"); done; done
for s in "${SEEDS[@]}"; do ADS+=("$NADAPT/seed$s/adapter"); done
have "$C" || { wait_ready 40; log "closed readout (S, N2, N against stock)"
  $PY -m nonrefusal.instruments.cot_diagnostic closed --adapter "${ADS[@]}" --out "$C" > "$LOG/closed.log" 2>&1; }

for a in "${ARMS[@]}"; do                                  # E (one vLLM server start per results dir)
  labels=(); todo=0
  for s in "${SEEDS[@]}"; do
    labels+=("$(label "$a" "$s")")
    have "${RESD[$a]}/judge_q36_t2048/mask_${labels[-1]}.json" || todo=1
  done
  (( todo )) || continue
  log "$a: Qwen3.6 judge"
  JUDGE_RES=${RESD[$a]}/judge_q36_t2048 JUDGE_MAX_TOKENS=2048 JUDGE_JSON_COMPACT=1 \
    bash scripts/spark/second_judge.sh judge "${labels[@]}" > "$LOG/q36_$a.log" 2>&1
done
log "ALL DONE"
