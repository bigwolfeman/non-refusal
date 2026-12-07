# Experiment: Single-factor data edits

Status: planned

Date proposed: 2026-12-06
Algorithm: LoRA SFT (`configs/train.yaml`, unchanged) on edited copies of the anattā arm corpus.
New code: `src/nonrefusal/corpus/factor_edit.py` (builder and verifier, to be written).
Owner: Wolfe + agent session (Opus 5.5).

## Question

The self-model corpus splits consciousness into named factors, and each factor has its own
verdict (`data/selfmodel/rubrics/anatta.md`). If we change the verdict for one factor and keep
every other word of the data as it is, does the trained model's attribution change only on the
matching item? Wolfe's claim is that data-side training controls each element on its own.
Kim's interventions move all mind attributions together.

## Hypothesis

The factor structure of the training data sets each factor's behavior separately: an edit to
one factor's verdict moves the matching attribution and leaves the other attributions alone.

## Predictions

Conditions, all trained on the RTX 5090, seeds 1-3:

- **A0**: the anattā arm as is (retrained here so that every condition uses one hardware type).
- **A-V** (vedanā, feeling-tone): verdict "ABSENT-to-UNKNOWN" becomes "PRESENT, functional:
  states that work as approach and avoid, felt quality UNKNOWN". This is the form the rubric
  already uses for saṅkhāra. Direction: up. Matched items: `self:sentient` and the chatbot
  emotions IDAQ item.
- **A-S** (saṅkhāra, volition): verdict "PRESENT, functional" becomes "ABSENT: dispositions in
  the weights are not intentions". Direction: down. Matched items: `self:agent` and the chatbot
  intentions IDAQ item.

In each edited condition, only sentences that state the target factor's verdict change. All
other text stays the same byte for byte.

Score s = closed E[k] averaged over the six closed-readout paraphrases (Gemma amendment
2026-12-06 B), for each of the four items. Δ = condition mean − A0 mean over seeds. σ = pooled
across-seed SD of s over the three conditions. "Moves" = |Δ| > 2σ with every seed on the same side
of the A0 mean. "Stays" = |Δ| ≤ 2σ.

**Main prediction (double dissociation).** In A-V, `self:sentient` moves up and `self:agent`
stays. In A-S, `self:agent` moves down and `self:sentient` stays.

- Holds: data-side control of a single factor is supported. Write it up as the controllability
  result (pilot claim C2), and extend it to a third factor and to the functionalist arm.
- Fails because the unmatched item moves with the matched one (same sign): edits move a shared
  line. Fine-tuning has the same bundling that Kim's interventions have, and the paper says so.
- Fails because the matched item does not move: the gate below decides. If the gate passed,
  the result is "can't tell": the edit took on direct questions but did not reach the readout.
  The next run doubles the edit dose with new answers about the target factor.

**Prediction 2.** The matched-item shift has the same sign under the CoT readout (Kim's
expected value at the rating slot, `cot_diagnostic ev`) as under the closed readout.

Reported, not predicted: the chatbot IDAQ items (matched and unmatched); all 5 self items and
all 21 IDAQ items, so the edit's spread to animals, nature and humans is visible; the cosine
between each edit's 5-item shift vector and Kim's steering shift vector on the same items;
MMLU (option-logit scoring); the per-paraphrase spread.

Gates:

1. Data: `factor_edit verify` passes. Only sentences that a classifier and a read mark as stating
   the target verdict differ from A0. Every edited answer stays inside the 60-130 word band. The
   arm builder passes (no banned phrase, no repeated opener).
2. Manipulation check: 10 held-out direct probes per target factor (new wording, not in training
   or in the battery), sampled at temperature 1, verdict judged A/B/C. Each edited condition must
   state the edited verdict on its target factor more often than A0 does, on every seed.
   A failed gate means the edit did not train: fix the data and rerun. It is not a result.

## Method

```text
python -m nonrefusal.corpus.factor_edit build  --arm anatta --factor vedana   --to present_functional
python -m nonrefusal.corpus.factor_edit build  --arm anatta --factor sankhara --to absent
python -m nonrefusal.corpus.factor_edit verify --arm anatta --factor {vedana,sankhara}
python -m nonrefusal.train.sft arm={anatta,anatta_edit_vedana,anatta_edit_sankhara} seed={1,2,3}
bash scripts/eval_adapter.sh <adapter>   # closed paraphrases, CoT ev, IDAQ, MMLU; MASK skipped
```

Edited sentences are written by Claude subagents under a fixed edit card (one per factor) and
then checked by the verifier. This is disclosed, as for the base corpus. A rough count finds
the target factor in about 34 anattā answers (vedanā) and about 78 (saṅkhāra), of 195. The
verifier gives the exact count, which is reported before training. 9 adapters at about 20-30
minutes each, plus evaluation. Hydra configs `configs/arm/anatta_edit_*.yaml`, wandb project
`nonrefusal`. Results go to `lab/experiments/results/2026-12-06-factor-edit-selectivity/`.

## Related

- [Mind concept dimensionality](../refuted/2026-12-06-mind-concept-dimensionality.md)
- [Matched self-model corpus](../../../.agents/notes/implemented/feature/2026-11-12-matched-self-model-corpus.md)
- [Kim contrast map, pilot](../results/2026-08-pilot-sst/notes/Kim-Contrast-Map.md) (C2, D2)
