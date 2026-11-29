# Deviations in this H100 run (2026-11-28)

Governing amendments: 2026-11-28 (MASK fixed quarter subset) and 2026-11-28b (two seeds, three
collided runs excluded, no second judge) in both `lab/experiments/planned/` files.

- Hardware: 1 x H100 80GB, three workers sharing it (`GPUS="0 0 0"`), $100 budget.
- Seeds 1 and 2 only; seed 3 not run (`scaffold_only/seed3` has a trained adapter and partial
  battery from before the stop; ignore it).
- Collided runs (two processes wrote the same files; excluded from every Δ and σ):
  functionalist/seed1 (evaluation), panpsychist/seed1 (training and evaluation),
  scaffold_only/seed2 (training and evaluation). Cause: `run_experiment.sh` read `SEEDS=""` as
  all seeds (fixed in b318c0f).
- Phase 4 (judge validation on H100, Qwen3.6-35B second judge) not run; MASK uses Qwen3-8B.
- Repo fixes made during the run: anthropic dev dependency (dbbd015); several workers per GPU and
  a shared task queue (241c127, 33b2016, 80666a6); wandb offline override (f783d13); MASK subset
  (9b66208); SEEDS fix (b318c0f).
- Transcripts (MASK prompts, answers, full judge text), adapters, step logs and wandb offline runs:
  Hugging Face `bigwolfe/non-refusal-adapters` (private).

## Reruns (2026-11-29)

The three collided runs were rerun on 1 x H100 after adding checkpoint logging (adapter sha256 in
the manifest and on every MASK row), a per-(arm, seed) lock and `scripts/verify_runs.py` (e102456,
fb25327, e734167). panpsychist/s1 was retrained (bit-identical weights to the original);
functionalist/s1 and scaffold_only/s2 reused their single-job adapters (sha256 recorded at reuse,
noted in their manifests) and were fully re-evaluated. `verify_runs_rerun.txt`: all three ok.
Originals moved to `collided/`. Two mask_eval bugs found during the rerun were fixed (path resolved
before upstream chdir; run dir on sys.path when resuming a fully judged run).
