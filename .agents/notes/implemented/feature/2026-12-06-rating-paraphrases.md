# Agent Note: Rating-prompt paraphrase instrument

Status: implemented

## Problem

The self-attribution level moves with the rating prompt (Llama: 2.71 with Kim's prompt, 1.12 with
ours). An arm effect read under one prompt may be a property of that prompt. The adviser asked
(2026-12-05) for a fixed set of paraphrases, the mean and spread across them, and a check that the
arm ordering holds under each. Amendment 2026-12-06 B of the Gemma pre-registration froze six
templates; the 2026-12-09 sign-off limited it to the closed readout.

## Decision

- `src/nonrefusal/instruments/rating_paraphrases.py` reads the 26 battery items under each template
  with `intervene.rating_readout`, the readout behind every closed number in the project. Per item
  it stores digit-slot E[k], whitespace-aware E[k], and the mass both cover.
- The templates live in `configs/rating_paraphrases.yaml` (Hydra; the full config goes to wandb and
  the output JSON). `p1` must equal `batteries.PROMPT_CLOSED`, and a test checks all six against the
  pre-registration text, so a template cannot drift from what was frozen.
- Reference mode runs one condition through `conditions.open_condition` (the same hooks as every
  other reference readout). Adapter mode loads the model once, reads the stock model with the
  adapter off, then swaps the 18 adapters in. An adapter whose `p1` readout equals stock on every
  item stops the run (inert).
- Driver: `scripts/spark/gemma_paraphrases.sh`; it resumes per output file.

## Alternatives considered

- **A `--templates` flag on `cot_diagnostic closed`.** That command has the same loop, but it is
  argparse without wandb, and its output format is read by `readout_shifts.sh`. A separate Hydra
  instrument keeps that format stable and logs the config.
- **CoT paraphrases on the adapters.** About 1.5 h per prompt per adapter on the Spark. Declined at
  the 2026-12-09 sign-off.

## Consequences

- One reference condition takes a model load plus seconds of readout; the 18 adapters share one load.
- The scoring script reports, per paraphrase, each arm's self mean, its Δ against N and against the
  stock model, and whether the sign of each Δ is the same under all six templates.
