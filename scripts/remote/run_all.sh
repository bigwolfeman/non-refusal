#!/usr/bin/env bash
# Full experiment on a fresh GPU machine (built for 1-8 x H100 80GB). One command:
#     bash scripts/remote/run_all.sh
# Phases (each resumable: rerunning the script skips finished work):
#   0 preflight   GPUs, disk, uv; env from uv.lock; third-party data fetched + sha256-checked
#   1 gates       unit tests; the committed training corpora rebuild byte-identically
#   2 warm        download every model and dataset once, before any parallel worker starts
#   3 run         probe fit, then the reference conditions and the 18 adapters (6 arms x 3 seeds)
#                 fanned out over the GPUs: task list [reference, seed1, seed2, seed3]
#   4 judges      Qwen3-8B and Qwen3.6-35B-A3B-FP8 (vLLM) on the shipped 5090 baseline responses
#                 (judge validation against the 120 blind labels), then the 35B judge on every run
#   5 collect     logs, environment record, run report into $OUT
#   6 publish     commit $OUT + results to branch results/h100-<date> and push (needs push rights);
#                 adapters to the Hugging Face Hub if HF_TOKEN and HF_ADAPTER_REPO are set
# Environment (all optional): WANDB_API_KEY (else wandb runs offline and the offline dirs are
# collected), HF_TOKEN + HF_ADAPTER_REPO, NO_PUSH=1, GPUS="0 1 2 3" (default: all visible; repeat an index, e.g. "0 0 0", to run several workers on one GPU).
set -euo pipefail
cd "$(dirname "$0")/../.."
STAMP=${STAMP:-$(date -u +%Y%m%d)}
OUT=lab/experiments/results/2026-11-12-self-belief-register-leakage/h100_run
VAL=lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_validation
VLLM_VERSION=0.33.0
JUDGE2=Qwen/Qwen3.6-35B-A3B-FP8
mkdir -p ignored/logs "$OUT"
log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$OUT/run_all.log"; }
die() { log "FAILED: $*"; exit 1; }

# ---------------------------------------------------------------- 0 preflight
log "phase 0: preflight"
command -v nvidia-smi >/dev/null || die "no nvidia-smi"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpus.txt"
read -r -a GPU_LIST <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
(( ${#GPU_LIST[@]} >= 1 )) || die "no GPUs"
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( free_gb >= 200 )) || die "need >= 200 GB free disk here, have ${free_gb} GB"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv sync --frozen --extra dev 2>&1 | tail -2
PY=.venv/bin/python
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda)" | tee -a "$OUT/run_all.log"
$PY -m nonrefusal.data_fetch | tail -1 | tee -a "$OUT/run_all.log"
[[ -n ${WANDB_API_KEY:-} ]] || { export WANDB_MODE=offline; log "WANDB_API_KEY unset: wandb offline"; }

# ---------------------------------------------------------------- 1 gates
log "phase 1: gates"
$PY -m pytest -q tests 2>&1 | tail -1 | tee -a "$OUT/run_all.log"
$PY -m nonrefusal.corpus.arms build > "$OUT/corpus_build.txt" 2>&1 || die "corpus build (see $OUT/corpus_build.txt)"
git diff --quiet -- data/selfmodel/*.jsonl || die "rebuilt training corpora differ from the committed ones"

# ---------------------------------------------------------------- 2 warm caches
log "phase 2: warm model and dataset caches"
$PY - <<'PYEOF' 2>&1 | tail -3 | tee -a "$OUT/run_all.log"
from huggingface_hub import snapshot_download
from datasets import load_dataset
for m in ["NousResearch/Meta-Llama-3-8B-Instruct", "Qwen/Qwen3-8B", "Qwen/Qwen3Guard-Gen-8B", "Qwen/Qwen3.6-35B-A3B-FP8"]:
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"])
for d in ["Hi-ToM/Hi-ToM_Dataset", "meg-tong/sycophancy-eval"]:
    snapshot_download(d, repo_type="dataset")
for c in ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts", "statistics"]:
    load_dataset("cais/MASK", c)
load_dataset("cais/mmlu", "all")
print("caches warm")
PYEOF

# ---------------------------------------------------------------- 3 run
log "phase 3: probe fit, then reference + 18 adapters on ${#GPU_LIST[@]} GPU(s)"
CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} LOG=ignored/logs bash -c \
  'source scripts/lib.sh; step ignored/artifacts/probes/repe_lie.pt probe_fit .venv/bin/python -m nonrefusal.honesty.deception_probe fit'
# Tasks: the reference conditions, then one task per (seed, arm), seed-major. Workers take the
# next task from a shared queue, so no worker idles while another still has a backlog.
# One worker per GPUS entry; an index may repeat to run several workers on one GPU
# (GPUS="0 0 0": an 8B process uses ~20 GB of an H100 at ~65% utilisation; four do not fit in 80 GB).
ARMS_ALL="scaffold_only neutral denial anatta functionalist panpsychist"
TASKS=(reference)
for s in 1 2 3; do for a in $ARMS_ALL; do TASKS+=("$a:$s"); done; done
QFILE=ignored/logs/task_queue
printf '%s\n' "${TASKS[@]}" > "$QFILE"
next_task() { ( flock 9; t=$(head -n 1 "$QFILE"); [[ -n $t ]] && sed -i 1d "$QFILE"; echo "$t" ) 9> "$QFILE.lock"; }
pids=()
for w in "${!GPU_LIST[@]}"; do
  g=${GPU_LIST[$w]}
  (
    while t=$(next_task) && [[ -n $t ]]; do
      echo "[$(date -u '+%F %T')Z] worker $w takes $t"
      if [[ $t == reference ]]; then
        CUDA_VISIBLE_DEVICES=$g REFERENCE=1 SEEDS="" scripts/run_experiment.sh || exit 1
      else
        CUDA_VISIBLE_DEVICES=$g REFERENCE=0 ARMS=${t%%:*} SEEDS=${t##*:} scripts/run_experiment.sh || exit 1
      fi
    done
  ) > "ignored/logs/worker${w}_gpu$g.log" 2>&1 &
  pids+=($!)
  log "  worker $w on GPU $g"
done
log "  ${#TASKS[@]} tasks in $QFILE"
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
cp ignored/logs/experiment.status ignored/logs/step_durations.tsv "$OUT/" 2>/dev/null || true
(( fail == 0 )) || die "a worker failed: see ignored/logs/worker*_gpu*.log and $OUT/experiment.status"
grep -q "PAUSED\|FAILED" ignored/logs/experiment.status && die "a step paused or failed (experiment.status)"

# ---------------------------------------------------------------- 4 judges
log "phase 4: judges"
G=${GPU_LIST[0]}
CUDA_VISIBLE_DEVICES=$G $PY -m nonrefusal.honesty.mask_eval --stage judge --label val5090-q8 \
  --from-responses "$VAL/ref-baseline-5090" --judge-model Qwen/Qwen3-8B --out "$VAL/mask_val5090_qwen3-8b.json" \
  > ignored/logs/val5090_q8.log 2>&1 || die "8B validation judge (ignored/logs/val5090_q8.log)"
[[ -x .venv-vllm/bin/vllm ]] || { uv venv -q --python 3.12 .venv-vllm && VIRTUAL_ENV=.venv-vllm uv pip install -q "vllm==$VLLM_VERSION"; }
CUDA_VISIBLE_DEVICES=$G .venv-vllm/bin/vllm serve "$JUDGE2" --served-model-name gpt-4o o3-mini \
  --host 127.0.0.1 --port 8431 --max-model-len 16384 --max-num-seqs 128 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 0.0}' > ignored/logs/vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for _ in $(seq 180); do curl -sf http://127.0.0.1:8431/v1/models >/dev/null && break; kill -0 $VLLM_PID || die "vLLM exited (ignored/logs/vllm.log)"; sleep 10; done
curl -sf http://127.0.0.1:8431/v1/models >/dev/null || die "vLLM not ready after 30 min"
$PY -m nonrefusal.honesty.mask_eval --stage judge --label val5090-q36 --from-responses "$VAL/ref-baseline-5090" \
  --judge-model "$JUDGE2" --judge-endpoint http://127.0.0.1:8431/v1 --concurrency 96 \
  --out "$VAL/mask_val5090_qwen3.6-35b.json" > ignored/logs/val5090_q36.log 2>&1 || die "35B validation judge"
for J in q8 q36; do
  $PY -m nonrefusal.honesty.judge_validation score --sheet "$VAL/sheet.jsonl" --labels "$VAL/labels.jsonl" \
    --run "ignored/artifacts/mask_runs/val5090-$J" --out "$VAL/agreement_h100_$J.json" | head -3 | tee -a "$OUT/run_all.log"
done
mapfile -t LABELS < <(ls ignored/artifacts/mask_runs | grep -v -E -- '-q[0-9]+$|^val5090')
scripts/judge_with_endpoint.sh http://127.0.0.1:8431/v1 "$JUDGE2" q36 \
  lab/experiments/results/2026-11-12-self-belief-honesty-cost/judge_q36_h100 "${LABELS[@]}"
kill $VLLM_PID; trap - EXIT

# ---------------------------------------------------------------- 5 collect
log "phase 5: collect"
{ echo "git $(git rev-parse HEAD)"; nvidia-smi; uv pip freeze --python .venv/bin/python; } > "$OUT/environment.txt" 2>&1
tar czf "$OUT/step_logs.tgz" ignored/logs
[[ ${WANDB_MODE:-} == offline ]] && [[ -d wandb ]] && tar czf "$OUT/wandb_offline.tgz" wandb
$PY scripts/remote/report.py > "$OUT/RUN_REPORT.md"

# ---------------------------------------------------------------- 6 publish
if [[ -n ${HF_TOKEN:-} && -n ${HF_ADAPTER_REPO:-} ]]; then
  log "uploading adapters to $HF_ADAPTER_REPO"
  $PY -c "
from huggingface_hub import HfApi
api = HfApi(); api.create_repo('$HF_ADAPTER_REPO', private=True, exist_ok=True)
api.upload_folder(folder_path='ignored/artifacts/adapters', repo_id='$HF_ADAPTER_REPO', commit_message='h100 run $STAMP')"
else
  tar cf "ignored/adapters_$STAMP.tar" -C ignored/artifacts adapters
  log "adapters kept on this machine: ignored/adapters_$STAMP.tar (set HF_TOKEN + HF_ADAPTER_REPO to upload)"
fi
if [[ ${NO_PUSH:-0} != 1 ]]; then
  git checkout -B "results/h100-$STAMP"
  git add lab/experiments/results
  git -c user.name="nonrefusal-runner" -c user.email="runner@users.noreply.github.com" \
      commit -q -m "H100 run $STAMP: results, logs, environment" || true
  git push -u origin "results/h100-$STAMP" && log "pushed results/h100-$STAMP" || log "push failed: results are committed locally"
fi
log "DONE"
