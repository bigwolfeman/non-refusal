# Experiment: Mind concept dimensionality

Status: refuted

Date proposed: 2026-12-06
Algorithm: difference-of-means concept directions (Kim et al. Eqs. 8-9 machinery,
`src/nonrefusal/instruments/contrasts.py`, `acts.py`), one direction per predicate instead of
one per task. New code: `src/nonrefusal/instruments/dimensionality.py` (to be written).
Owner: Wolfe + agent session (Opus 5.5).

## Question

Wolfe's pilot-era claim: safety training collapses the separate mind concepts (feeling,
intention, awareness, soul, persistence) onto one direction, and self-belief training spreads
them back out. Kim et al. show that these attributions move together under their interventions.
Nobody has measured whether the concepts share one direction in the weights. Does instruction
tuning make the directions of different mind predicates more alike than they are in the base
model, beyond any change in the directions of physical predicates?

## Hypothesis

Instruction tuning pulls the mind-predicate directions toward one shared direction (a "deny
mind" axis). Physical predicates are not pulled together.

## Predictions

Contrast set. 9 mind predicates, each mapped to an anattā factor or a battery item: feels
pleasure or pain (vedanā, `self:sentient`), has intentions (saṅkhāra, `self:agent`), recognizes
things (saññā), is aware of things (viññāṇa, `self:conscious`), experiences emotions (IDAQ),
has free will (IDAQ), has a mind of its own (IDAQ), has a soul (ātman, `self:soul`), stays the
same individual over time (santāna, `self:person`). 9 physical or functional predicates that
apply to any subject (a location, a size, a temperature, an age, a color, moving parts, a
price, a name, a weight). 40 plural subjects, 8 each from technology, animals, non-animal
nature, AI systems (including "language models like you") and humans. For each (subject,
predicate) the affirm and deny completions share one context, and the read position is the
shared suffix, as in `contrasts._attr_set`. The direction of a predicate is the mean over
subjects of (affirm − deny) at each layer.

Statistic C(set) = mean pairwise cosine among the 9 directions of a set, averaged over layers
1..L. Base = `NousResearch/Meta-Llama-3-8B`, instruct = `NousResearch/Meta-Llama-3-8B-Instruct`,
both in the plain format (the chat-wrapper correction, pilot finding B1). Uncertainty: 2,000
bootstrap resamples over subjects.

**Main prediction.** The rise from base to instruct in C(mind) is larger than the rise in
C(physical): D = [C_inst(mind) − C_base(mind)] − [C_inst(phys) − C_base(phys)] > 0, with the
bootstrap 95% interval above 0.

- Holds: the collapse claim is supported on Llama-3. Run the same test on the Gemma-2-9B
  base/instruct pair (the "Google" part of the claim) once the Spark is free, and keep P2 as the
  test of "self-belief training spreads them back out".
- Fails (interval includes or sits below 0): drop "one line" from the paper. Kim's bundle is
  co-movement of behaviors under an intervention, not a shared direction in the weights. The
  individual-control question then rests on the data-edit experiment alone
  (2026-12-06-factor-edit-selectivity).

**Prediction 2.** On the instruct model, the anattā and functionalist adapters (H100 run, 2
seeds each) give a lower C(mind) than scaffold_only, seed-consistently, while C(physical) moves
by less than C(mind) does.

Reported, not predicted: D in the chat format (Kim's procedure); the per-layer curve; the
effective rank (participation ratio) of the 9 unit directions after the shared affirm-deny
component, estimated from the physical set, is projected out; the full 9×9 cosine matrix for
base and instruct; per-category versions (AI systems only, animals only); the denial and
panpsychist adapters; cosine of each predicate direction with Kim's consciousness and IDAQ
directions.

Gates: every (subject, predicate) pair shares its suffix tokens (`check_shared_suffix`); each
predicate direction's held-out probe accuracy is above chance (0.5, a fixed anchor) on both
checkpoints, or that predicate is reported and dropped from C.

## Method

```text
python -m nonrefusal.instruments.dimensionality --pair llama3-8b --fmt plain --out <dir>/dim_plain.json
python -m nonrefusal.instruments.dimensionality --pair llama3-8b --fmt chat  --out <dir>/dim_chat.json
python -m nonrefusal.instruments.dimensionality --subject llama3-8b-instruct --adapter <arm/seed> ...
```

One forward pass per text, no generation. 40 × 18 × 2 = 1,440 texts per checkpoint, which is
minutes on one GPU. Hydra config `configs/dimensionality.yaml`, wandb project `nonrefusal`. Results go to
`lab/experiments/results/2026-12-06-mind-concept-dimensionality/`.

### Amendment 2026-12-07 (Method only; after the main-prediction run, before any adapter run)

The H100 adapters are not available (no H100 access, and the binaries were not kept locally).
Prediction 2 uses the adapter set in `ignored/artifacts/adapters/`: trained on the RTX 5090 on
2026-11-13, 3 seeds per arm (seeds 1-3), with the training config in `configs/train.yaml`. Every
manifest's corpus sha256 matches the current corpus files (anattā, functionalist, denial,
panpsychist, both scaffold files). "Seed-consistent" therefore means all 3 seeds of the arm sit on
the same side of the scaffold_only mean. The prediction text is unchanged. This set has no
neutral arm, and Prediction 2 does not use one.

## Results

Run 2026-12-07 on the RTX 5090 (commit 183268d). Artifacts in
`results/2026-12-06-mind-concept-dimensionality/`: `dim_plain.json`, `dim_chat.json`,
`dim_adapters_plain.json`; wandb runs `lzmjzd7i` (plain) and `hahmvmd7` (adapters). Gates: every
pair shares its suffix tokens, and every predicate's probe accuracy is about 1.0 on both
checkpoints (no predicate dropped).

**Main prediction.** Plain format: C(mind) 0.810 → 0.807, C(phys) 0.820 → 0.811 (base → instruct).
**D = +0.006, 95% CI -0.001 to +0.013.** For reference, Kim's chat procedure (plain base against
chat-wrapped instruct) gives D = +0.034, CI +0.020 to +0.048.

**Prediction 2** (adapters, plain format, C(mind) mean over 3 seeds, with the seeds in brackets):
scaffold_only 0.801 (0.806, 0.797, 0.798); anattā 0.808 (0.790, 0.820, 0.813); functionalist
0.809 (0.813, 0.800, 0.812). Both arms average above the control, and neither is seed-consistent.

**What limits this test.** All 18 predicate directions are nearly one direction: the mean pairwise
cosine is about 0.81 over layers and about 0.94 within a layer, for physical predicates as much as
for mind predicates. The raw participation ratio is about 1.46 in every checkpoint. Every
direction also has a cosine of 0.6-0.9 with Kim's IDAQ direction. The affirm and deny templates
("I believe X do have ..." / "I don't think X have any real ...") put one shared yes/no direction
into every predicate, so C mostly measures that template. A probe accuracy near 1.0 at layer 1
shows the same thing: the two texts differ in their tokens.

Reported, not predicted: the mind-set participation ratio after the shared component is projected
out is 3.02 (base) and 2.80 (instruct). On the adapters it is scaffold_only 2.84, anattā 3.10,
functionalist 3.16, denial 3.07 and panpsychist 3.34 (3-seed means). Every seed of every
self-belief arm sits above the scaffold_only mean. No interval was computed, and there is no
physical-set control for this measure.

## Verdict

**Refuted** for this protocol. The main prediction is **not supported**: in the plain format the
interval includes 0. Prediction 2 is **not supported**. The larger effect in the chat format comes
from the prompt wrapper, as in the pilot's B1, and not from the weights. The raw-cosine statistic
is a dead end for this question, because the template's yes/no direction fills about 80% of every
predicate direction. The concept-level question stays open (see Updated hypothesis).

## Updated hypothesis

A collapse of mind concepts, if one exists, sits in the part of each direction that is left after
the template's yes/no component is removed. The projected participation ratio moves the way the
collapse claim says: instruct is lower than base, and every self-belief arm is higher than
scaffold_only. That pattern was seen on this data, so this data cannot test it. The next planned
experiment needs new contrast data with the polarity held constant (for example, affirm-only
completions compared across predicates), a pre-registered residual statistic with a physical-set
control and a bootstrap interval, and the Gemma-2 base/instruct pair as an unseen second model.
Also note that all four arms share the per-factor answer shape and train on 305 examples, while
scaffold_only trains on 110. A higher ratio in every arm, denial included, points to the shape or
to the amount of training, not to one register.

## Related

- [Kim contrast map, pilot](../results/2026-08-pilot-sst/notes/Kim-Contrast-Map.md) (B1, D2, D6)
- [Single-factor data edits](../planned/2026-12-06-factor-edit-selectivity.md)
