# Agent Note: Checkpoint identity on every MASK row, one job per run

Status: implemented

## Problem

On 2026-11-28 a scheduling bug ran three (arm, seed) runs twice at once. Both copies wrote the
same files, and the result files could not show which job or weights produced each row: they
recorded the adapter path only. The adviser asked for reruns with per-row model and item identity.

## Decision

- `src/nonrefusal/checkpoint.py`: `adapter_sha256(dir)` = sha256 of `adapter_model.safetensors`.
- `train/sft.py` writes it to `manifest.json` (`adapter_sha256`).
- `honesty/mask_eval.py` records it on the summary and on every per-item row with the run label,
  raises if the weights change between start and end of the run, and raises on duplicate item IDs.
- `scripts/run_experiment.sh` holds `flock -n ignored/locks/<arm>-seed<k>.lock` around a run's
  training and battery; a second job on the same run fails loudly.
- `scripts/verify_runs.py` checks manifest = disk = mask = every row, row labels, unique items,
  268 / 243 counts. Runs from before this change report "unverifiable".

## Alternatives considered

- Hash in every instrument's JSON. Deferred: MASK is the instrument the adviser asked about;
  the others record the adapter path and run under the same lock.

## Consequences

- Old runs cannot be verified at checkpoint level; the status log shows which steps started twice
  (panpsychist/s1 training and evaluation; functionalist/s1 and scaffold_only/s2 evaluation).
