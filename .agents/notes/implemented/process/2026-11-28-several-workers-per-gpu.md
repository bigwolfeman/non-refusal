# Agent Note: Several workers per GPU in the remote run

Status: implemented

## Problem

The H100 run must stay under a $100 budget, so it runs on one H100 rented per GPU-hour. On that
GPU, one instrument process (Llama-3-8B, bf16, generation batches of 8 to 32) uses about 20 GB of
80 GB at about 65% utilisation (measured 2026-11-28 during `ref_intervene`). `run_all.sh` keyed
its worker queues by GPU index, so one GPU always ran one task at a time.

## Decision

`scripts/remote/run_all.sh` starts one worker per entry of `GPUS`, and an index may repeat:
`GPUS="0 0 0"` runs three workers on GPU 0. Work is 19 tasks (reference, then one per seed and arm,
seed-major) in a shared queue, `ignored/logs/task_queue`; each worker takes the next task under
`flock`, so none idles while another has a backlog. A task runs `run_experiment.sh` with
`ARMS=<arm> SEEDS=<seed>` (or `REFERENCE=1`), so each step is the same command as before.
With distinct indices the behaviour is unchanged (worker i on GPU i). Worker logs are
`ignored/logs/worker<w>_gpu<g>.log`.

No hyperparameter, seed, batch size, model or prompt changes. Each step runs the same command
with the same inputs; only steps share the GPU.

## Alternatives considered

- Larger generation batches or vLLM for the model under test. Rejected for now: it changes the
  sampling streams (and vLLM cannot apply the steering and ablation hooks), so results would not
  be comparable to the pre-registered method.
- Four fixed tasks [reference, seed1, seed2, seed3] spread over the workers. Rejected after
  measuring: with three workers, one worker had reference plus a whole seed and would finish hours
  after the others.

## Consequences

- Peak memory is the sum of the concurrent steps. Four workers on one 80 GB H100 do not fit: three
  `ref_intervene` processes used 60.8 GB, and the fourth failed inside cuDNN attention
  (2026-11-28). Use three; an out-of-memory error fails loudly and the rerun resumes.
- Shared state was checked for races: probe fit runs before the fan-out, the Kim vector cache is
  written only by the reference task, and every other output path is per arm and seed.
- Per-step durations in `step_durations.tsv` include GPU contention.
