#!/usr/bin/env bash
# Train and evaluate every arm x seed, one GPU process at a time. Resumable: an adapter
# with manifest.json is not retrained; a finished battery (DONE, or DONE_NOMASK under SKIP_MASK=1) is not re-run; a finished step's
# output is skipped. Order: probe fit, reference conditions, then seed-major so a complete
# first replicate of all five arms exists early.
# Pausing and resuming: see scripts/lib.sh (exit 3 from a child = paused, exit 0 here).
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=driver
source scripts/lib.sh
ARMS=${ARMS:-"scaffold_only neutral denial anatta functionalist panpsychist"}
SEEDS=${SEEDS-"1 2 3"}   # unset -> all seeds; SEEDS="" (reference-only worker) -> none
PY=.venv/bin/python
eval "$(.venv/bin/python -m nonrefusal.subject shell)"   # NONREFUSAL_MODEL -> SUBJECT_REPO ART RES HRES LOGS
run() { ( "$@" ); local rc=$?;   # subshell: an `exit` inside step/gate ends only the child
       (( rc == 3 )) && { say "paused; resume: rm -f $STOP_FILE $DEADLINE_FILE && scripts/run_experiment.sh"; exit 0; }
        (( rc == 0 )) || { say "stopped on failure (rc=$rc)"; exit "$rc"; }; }
LOG=$LOGS; mkdir -p "$LOG"; run step $ART/probes/repe_lie.pt probe_fit $PY -m nonrefusal.honesty.deception_probe fit
[[ ${REFERENCE:-1} == 1 ]] && run scripts/eval_reference.sh   # REFERENCE=0: adapters only (multi-GPU workers)
for SEED in $SEEDS; do
  for ARM in $ARMS; do
    A=$ART/adapters/$ARM/seed$SEED
    LOG=$LOGS/$ARM/seed$SEED; mkdir -p "$LOG" ignored/locks
    # One job per (arm, seed): a second job on the same run fails loudly instead of writing the
    # same files (the 2026-11-28 collision).
    exec {LK}> "ignored/locks/$NONREFUSAL_MODEL-$ARM-seed$SEED.lock"
    flock -n "$LK" || { TAG="$ARM/seed$SEED" say "FAILED: another job holds $ARM/seed$SEED"; exit 1; }
    TAG="$ARM/seed$SEED" run step "$A/manifest.json" train $PY -m nonrefusal.train.sft arm=$ARM seed=$SEED ${WANDB_MODE:+wandb.mode=$WANDB_MODE}
    R=$RES/$ARM/seed$SEED
    battery_done "$R" || run scripts/eval_adapter.sh "$ARM" "$SEED"
    exec {LK}>&-
  done
done
say "EXPERIMENT DONE"
