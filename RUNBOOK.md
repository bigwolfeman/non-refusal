# Runbook: full experiment on rented GPUs

For an operator or agent running this repository on a fresh machine. Read this file to the end
before starting.

## What to provision

- 1 to 8 NVIDIA H100 80GB (more GPUs finish sooner; the work splits into 4 tasks, so more than
  4 GPUs gives no speedup). Grace Blackwell also works.
- At least 200 GB free disk in the repository's filesystem.
- Linux with a recent NVIDIA driver (CUDA 12.8+), git, curl, Python 3.12 available to `uv`.
- Outbound internet to github.com, huggingface.co, pypi.org, download.pytorch.org.
- Optional secrets: `WANDB_API_KEY`; `HF_TOKEN` + `HF_ADAPTER_REPO` (a private model repo name
  to receive the trained adapters); push rights to this GitHub repository for the results branch.

## What to run

```sh
git clone <this repository> && cd non-refusal
bash scripts/remote/run_all.sh 2>&1 | tee run_all.out
```

That is the whole job. Rerunning the same command after an interruption resumes: finished steps
are skipped. Expected wall time on 4 x H100: roughly 10 to 16 hours (not yet measured; the
longest single step is the MASK benchmark, about 1 to 1.5 hours per condition on an RTX 5090).

## What it does

`scripts/remote/run_all.sh` explains each phase at the top of the file. In short: environment
from `uv.lock`; third-party data fetched and checked against pinned sha256 hashes; unit tests;
a check that the committed training corpora rebuild byte-identically; model and dataset caches;
then 6 arms x 3 seeds of LoRA training and the full instrument battery, plus three adapter-free
reference conditions; then two MASK judges; then a facts-only report, committed and pushed to
the branch `results/h100-<date>`.

## Rules (do not break these)

1. **Do not edit** anything under `lab/experiments/planned/`, `data/`, `configs/`, or the
   predictions in any file. These are pre-registered; changing them invalidates the experiment.
2. **Do not change hyperparameters, seeds, batch sizes, models, or prompts** to make a step pass.
3. A failure is a result to report, not a problem to work around. Allowed fixes are
   environment-only: installing a missing system package, freeing disk, retrying a network
   download, or lowering nothing but parallelism (`GPUS="0"`). Anything else: stop and report.
4. Every step fails loudly on purpose (judge timeouts, parse-rate floors, hash mismatches,
   inert adapters). Do not catch, skip, or silence these.
5. Do not delete `ignored/` between attempts; it holds the resumable state.

## When something fails

Report, verbatim: the last 40 lines of `run_all.out`, `ignored/logs/experiment.status`, and the
failing step's log (its path is printed in the FAILED line). Then stop.

## What comes back

- Branch `results/h100-<date>`: every result JSON under `lab/experiments/results/`, the run log,
  per-step durations, `environment.txt` (GPU, driver, exact package versions, git revision),
  `RUN_REPORT.md`, compressed step logs, and wandb offline runs if no API key was given.
- Adapters: uploaded to `HF_ADAPTER_REPO` if set, otherwise `ignored/adapters_<date>.tar` on the
  machine (copy it off before releasing the machine).
