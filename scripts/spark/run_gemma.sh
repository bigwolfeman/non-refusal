#!/usr/bin/env bash
# Gemma-2-9B-IT replication on the DGX Spark (one GB10, 128 GB unified memory). One command:
#     bash scripts/spark/run_gemma.sh            # WORKERS=2 by default
# Pause at the next step boundary: touch ignored/STOP. Resume: rm ignored/STOP and rerun.
# SKIP_MASK=1 bash scripts/spark/run_gemma.sh runs everything except MASK and the deception probe
# (scripts/lib.sh); the same command without SKIP_MASK later adds only those steps.
# Phases (each resumable; rerunning skips finished work):
#   0 checks   GPU, env from uv.lock (Python 3.12), third-party data sha256, unit tests
#   1 first    worker 0: probe fit, then the reference intervene run (the Arditi safety selection
#              that every later run reuses); workers 1..W-1 meanwhile train seed-1/seed-2 adapters
#   2 queue    all workers take tasks from one queue: the rest of the reference conditions, then
#              one task per (seed, arm), seed-major (train if missing, then the full battery)
# Results: lab/experiments/results/2026-12-03-gemma2-replication/; binaries ignored/artifacts/gemma2-9b-it/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export NONREFUSAL_MODEL=gemma2-9b-it PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$HOME/.local/bin:$PATH"
# One Gemma process already keeps the GB10 at ~96% (measured: ~220 tok/s from batch 64 up), so
# extra workers only overlap model loads and CPU phases. Each worker is capped so two fit in
# the 121 GB of unified memory with room for the OS (Gemma-2 KV cache: ~344 KB per token).
WORKERS=${WORKERS:-2}
export NONREFUSAL_GPU_MEM_FRACTION=${NONREFUSAL_GPU_MEM_FRACTION:-0.42}
SEEDS_ALL=${SEEDS_ALL:-"1 2 3"}
ARMS_ALL="scaffold_only neutral denial anatta functionalist panpsychist"
PY=.venv/bin/python
uv sync --frozen --extra dev --python 3.12 2>&1 | tail -1
export PATH="$PWD/.venv/bin:$PATH"     # tests spawn `python`; the Spark has only python3 on PATH
eval "$($PY -m nonrefusal.subject shell)"
mkdir -p "$LOGS" ignored/locks
source scripts/lib.sh                  # battery_done (SKIP_MASK-aware completion markers)
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/run_gemma.log"; }
die() { log "FAILED: $*"; exit 1; }
[[ -n ${WANDB_API_KEY:-} ]] || export WANDB_MODE=${WANDB_MODE:-offline}

# ---------------------------------------------------------------- 0 checks
log "phase 0: checks ($SUBJECT_REPO, $WORKERS workers)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a "$LOGS/run_gemma.log"
$PY -c "import torch, sys; assert torch.cuda.is_available(); print('python', sys.version.split()[0], 'torch', torch.__version__)" | tee -a "$LOGS/run_gemma.log"
$PY -m nonrefusal.data_fetch | tail -1 | tee -a "$LOGS/run_gemma.log"
$PY -m pytest -q tests 2>&1 | tail -1 | tee -a "$LOGS/run_gemma.log"
$PY -m nonrefusal.corpus.arms build > "$LOGS/corpus_build.txt" 2>&1 || die "corpus build"
git diff --quiet -- data/selfmodel/*.jsonl || die "rebuilt training corpora differ from the committed ones"

# ---------------------------------------------------------------- 1 first
log "phase 1: probe fit + reference intervene (safety selection); seed-1/2 training alongside"
(
  LOG=$LOGS; source scripts/lib.sh
  step "$ART/probes/repe_lie.pt" probe_fit $PY -m nonrefusal.honesty.deception_probe fit
  REF_INTERVENE_ONLY=1 scripts/eval_reference.sh
) > "$LOGS/worker0_phase1.log" 2>&1 &
p0=$!
pids=()
read -r -a SEED_LIST <<< "$SEEDS_ALL"
for ((w = 1; w < WORKERS; w++)); do
  s=${SEED_LIST[$(( (w - 1) % ${#SEED_LIST[@]} ))]}
  SEEDS=$s scripts/train_all.sh > "$LOGS/worker${w}_train_seed$s.log" 2>&1 &
  pids+=($!)
done
# exit 3 from a step = paused (ignored/STOP or ignored/DEADLINE, scripts/lib.sh); anything else non-zero = failed
paused=0
for p in "$p0" "${pids[@]}"; do
  rc=0; wait "$p" || rc=$?
  (( rc == 3 )) && paused=1
  (( rc == 0 || rc == 3 )) || die "phase 1 worker (see $LOGS/worker0_phase1.log, $LOGS/worker*_train_*.log)"
done
(( paused == 0 )) || { log "paused in phase 1; rm -f ignored/STOP ignored/DEADLINE and rerun to resume"; exit 0; }

# ---------------------------------------------------------------- 2 queue
log "phase 2: queue over the reference conditions and every (seed, arm)"
TASKS=(reference)
for s in $SEEDS_ALL; do for a in $ARMS_ALL; do TASKS+=("$a:$s"); done; done
QFILE=$LOGS/task_queue
printf '%s\n' "${TASKS[@]}" > "$QFILE"
next_task() { ( flock 9; t=$(head -n 1 "$QFILE"); [[ -n $t ]] && sed -i 1d "$QFILE"; echo "$t" ) 9> "$QFILE.lock"; }
pids=()
for ((w = 0; w < WORKERS; w++)); do
  (
    while t=$(next_task) && [[ -n $t ]]; do
      echo "[$(date '+%F %T')] worker $w takes $t"
      if [[ $t == reference ]]; then
        REFERENCE=1 SEEDS="" scripts/run_experiment.sh || exit 1
      else
        REFERENCE=0 ARMS=${t%%:*} SEEDS=${t##*:} scripts/run_experiment.sh || exit 1
      fi
    done
  ) > "$LOGS/worker${w}.log" 2>&1 &
  pids+=($!)
done
log "  ${#TASKS[@]} tasks, $WORKERS workers"
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
(( fail == 0 )) || die "a worker failed: see $LOGS/worker*.log and ignored/logs/experiment.status"
# run_experiment.sh exits 0 when paused, so completion is read from the outputs themselves.
missing=()
battery_done "$RES/reference" || missing+=(reference)
for s in $SEEDS_ALL; do for a in $ARMS_ALL; do battery_done "$RES/$a/seed$s" || missing+=("$a:$s"); done; done
(( ${#missing[@]} == 0 )) || { log "not finished (paused?): ${missing[*]}; rerun to resume"; exit 0; }
log "$(done_marker)"
