# Agent Note: Public repository and one-command remote run

Status: implemented

## Problem

The full experiment moves to rented H100s from a startup whose runner works from a public git
repository and written instructions; no agent can be attached to the machine. The repository
also bundled third-party data it may not redistribute, carried the 5090's partial results at the
paths the resumable driver writes to, and the control arm did not match the self-model arms in
training amount.

## Decision

- `scripts/remote/run_all.sh` is the single entry point (`RUNBOOK.md` is the operator's guide):
  env from `uv.lock`, data fetch with sha256 pins, gates (tests, byte-identical corpus rebuild),
  cache warm-up, then [reference, seed1, seed2, seed3] fanned out over the GPUs
  (`run_experiment.sh` with `REFERENCE` / `SEEDS`), then both MASK judges, a facts-only report
  (`scripts/remote/report.py`), and a push of results to `results/h100-<date>`.
- Third-party files without redistribution rights (Chua et al. consciousness corpus, whose ToS
  forbids bulk redistribution; Apollo's facts CSV, no licence) are fetched by
  `python -m nonrefusal.data_fetch`, pinned to a source commit and to the sha256 of the bytes
  the 5090 run used, and removed from git history. The unused MoToMQA CSV is deleted.
  `DATA_LICENSES.md` records every source's terms; code is MIT.
- The 5090 partial results move to `rtx5090_partial/` so the H100 run cannot skip its own steps.
- Judge validation ships the exact 5090 baseline responses the 120 blind labels were made on, and
  the H100 run judges them with both judges (`mask_eval --from-responses`).
- Neutral-content arm (`neutral`): same slots, voices, pools and length band as the self-model
  arms, neutral topics; it becomes the reference for every Δ (pre-registration amendments
  2026-11-27). `scripts/judge_with_endpoint.sh` is the one copy-and-judge loop for the Spark and
  H100 paths.
- Git history rewritten to a GitHub noreply author before the first push.

## Alternatives considered

- Keep the restricted data in the repo and make it private. Rejected: the runner needs a public
  repository, and the corpus ToS forbids bulk redistribution regardless.
- Reuse the 5090 reference results on the H100. Rejected (Wolfe): mixes hardware between
  conditions; the redo costs about 5 GPU-hours.
- Keep C as the reference and report N only as a check. Rejected: C differs from every arm in
  steps and form; with N available before any data, N is the correct reference.
- Swap Apollo's facts CSV for RepE's MIT original. Rejected: different bytes would change the
  probe; fetching Apollo's exact file keeps the inputs identical.

## Consequences

- The first H100 run is the first real test of the multi-GPU fan-out and the vLLM 0.33.0 judge;
  both fail loudly and resume.
- Alpaca's CC BY-NC 4.0 subset makes the repository's data non-commercial.
- Wall time on H100 is an estimate until the run's `step_durations.tsv` comes back.
