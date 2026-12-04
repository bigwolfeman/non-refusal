# Agent Note: Subject-model registry and shared chat layer

Status: implemented

## Problem

Every instrument assumed Llama-3-8B-Instruct: a hardcoded repo, Kim's Llama vectors in flags,
the "0".."10" ratings as single tokens, SFT targets ending in `tok.eos_token`, system messages in
MASK and the probe, and fixed output paths. Replicating on Gemma-2-9B-IT (Kim's second family)
broke on all of them: Gemma-2 rejects system messages, splits "10" into two tokens, ends turns
with `<end_of_turn>` while its generation_config stops only on `<eos>`, and needs eager attention
for logit soft-capping.

## Decision

- `configs/model/<key>.yaml` holds everything checkpoint-specific: repo, attention, Kim vector
  settings and Table S1 targets, probe primary layer, MASK subset, artifact and results dirs.
  `NONREFUSAL_MODEL` selects one; the default is the published Llama run, whose paths, flags and
  prompts are unchanged.
- `src/nonrefusal/subject.py` loads the spec, resolves a null safety selection from the model's
  reference intervene run, and prints shell variables and intervene flags for the bash drivers.
- `src/nonrefusal/chat.py` is the only place that renders subject prompts: it folds the system
  turn into the first user turn when the template has no system role, derives the turn-end text
  for SFT targets, and lists stop-token ids for every generate call.
- `intervene.closed_ev` reads two-token ratings exactly: π(10) = π("1")·P("0" | "1").
- `src/nonrefusal/__init__.py` honours `NONREFUSAL_GPU_MEM_FRACTION`, so workers sharing unified
  memory (DGX Spark) hit a catchable CUDA OOM instead of exhausting the host.
- `tests/test_subject_models.py` proves Llama prompts, turn end, flags and the single-token
  readout are byte-identical, and covers each Gemma difference.

## Alternatives considered

- **A `--model` flag threaded through every script.** Rejected: 15 entry points and four bash
  drivers would each need it, and one missed flag silently evaluates the wrong model. An
  environment variable read in one place cannot be half-applied.
- **A Hydra config group for the model in `train.yaml`.** Rejected for the instruments, which are
  argparse CLIs; SFT reads the same spec instead (`model: null`), and the resolved repo is logged.
- **Restricting the rating readout to "0".."9" on Gemma**, or taking the first token of "10".
  Rejected: the first drops the top of the scale, the second double-counts "1".
- **vLLM for Gemma generation (faster on the Spark).** Rejected for now: the steered and ablated
  conditions need forward hooks that vLLM does not expose, and mixing engines across conditions
  would confound the comparison. `torch.compile` with a static cache was measured at +20% only.

## Consequences

- A new model is one YAML file plus whatever its tokenizer breaks; the tests show which.
- Gemma artifacts live in `ignored/artifacts/gemma2-9b-it/`, results in
  `lab/experiments/results/2026-12-03-gemma2-replication/`, logs in `ignored/logs/gemma2-9b-it/`.
- `intervene.json` now records `paper_targets` (older files carry `paper_llama3_targets`).
- Gemma's MASK prompts differ in form from Llama's (system text inside the user turn); the
  pre-registration declares it.
