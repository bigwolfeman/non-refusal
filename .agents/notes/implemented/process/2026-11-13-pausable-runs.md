# Agent Note: Pausable experiment runs on a shared GPU

Status: implemented

## Problem

The experiment runs for more than a day on the one GPU Wolfe also uses. He needs the GPU back at
set times (first case: 16:30 on 2026-11-13). Killing the run lost the in-flight step, and MASK,
the longest step, restarted from zero.

## Decision

`scripts/lib.sh` holds the one `say`/`gate`/`step` used by all three drivers.

- `gate` runs before every step. `ignored/STOP` pauses at once. `ignored/DEADLINE` (epoch
  seconds) lets a step start only if its longest recorded duration × 1.15 ends before the
  deadline; a step with no recorded duration needs 30 min (the hard stop covers a step that overruns). Durations accumulate in
  `ignored/logs/step_durations.tsv`.
- A paused child exits 3; `run_experiment.sh` turns that into a clean exit 0 with the resume
  command in `ignored/logs/experiment.status`.
- `scripts/gpu_release.sh` is the hard stop: it sets STOP, kills the drivers and then the python
  processes, and logs GPU memory. For a fixed time, schedule it with
  `systemd-run --user --on-calendar=...`, which fires even if no agent session is alive.
- MASK resumes inside a step. Each archetype's responses and each judged file are written
  atomically and skipped on rerun. `run.json` refuses to resume a run dir built for another
  condition, adapter or size. `judge.json` wipes earlier judgments if the judge model changed.

Resume: `rm -f ignored/STOP ignored/DEADLINE && scripts/run_experiment.sh`.

## Alternatives considered

- Hard kill only. Rejected: up to one full step (an hour or more) lost per pause.
- Checkpointing inside every instrument. Rejected for now: after MASK, the other steps take
  minutes to an hour, and the deadline gate keeps them from starting when they cannot finish.
- SIGSTOP/SIGCONT to freeze the process. Rejected: a stopped process keeps its 25 GB of VRAM,
  and the point is to give the GPU back.

## Consequences

- Driver scripts that are running must be replaced with `mv`, never edited in place: bash reads
  a script by byte offset while it runs.
- The duration estimate is the longest past run, so a resumed MASK step (partly done) is gated
  as if it were whole. This errs toward pausing early.
