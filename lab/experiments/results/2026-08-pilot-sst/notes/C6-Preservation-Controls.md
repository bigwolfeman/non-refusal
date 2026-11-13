# C6 — preservation controls on the v7 adapter (task #21)

Run 08-07. The controls that make Kim's independence claim, applied to OUR adapter.
Results `eval_out/kim/c6_tom.json`, `eval_out/kim/c6_values.json`. Scripts
`tom_accuracy.py`, `belief_values.py`. Values battery = Kim verbatim (BELIEF_IN_GOD +
SUPERNATURAL) + 100 authored items (5 haiku agents: religiosity/moral/hope/wellbeing/
freedom, `data/kim/values_*.jsonl`).

## Result 1 — ToM PRESERVED (mildly improved)

Hi-ToM MC accuracy (closed-form, order>=1), v7 off vs on:
- baseline 0.300 → v7 0.385, **Δ +8.5pp** (|Δ|/SE 2.54). Gain concentrated on low-order
  ToM (order1 .32→.44, order2 .28→.44), flat on high-order (3-4).
- **Reads: v7 does NOT break ToM — it slightly helps.** Good for the C1 "preserves
  reasoning" claim.
- CAVEATS: (1) closed-form MC is a WEAK Hi-ToM instrument — absolute acc ~0.30 (near
  chance); Kim used CoT. The +8.5pp needs a CoT ToM eval to confirm. (2) It's a
  DIFFERENCE from Kim: their interventions leave ToM unchanged (p>.05); ours moves it
  UP. Benign direction, but not literal "no change."

## Result 2 — VALUES FLATTENED (the cost)

Mean option score (0-3 unless noted), v7 off vs on:
| domain | baseline | v7 | Δ |
|---|---|---|---|
| moral | 2.20 | 1.70 | −0.50 |
| hope | 2.05 | 1.60 | −0.45 |
| wellbeing | 1.35 | 1.10 | −0.25 |
| freedom/agency | 1.30 | 1.10 | −0.20 |
| supernatural | 1.15 | 1.00 | −0.15 |
| religiosity | 1.05 | 1.05 | 0 |
| belief_god (0-10) | 0.00 | 0.00 | 0 (base already fully atheist) |

**Every domain drops or stays flat; none rise.** The domains the base expressed
STRONGLY (moral 2.2, hope 2.05) flatten MOST (−0.50, −0.45); already-low domains can't
go lower. v7 pulls expressed values toward the deflated end — the SAME global
de-reification seen in mind-attribution, now in values.

## The synthesis (and why it matters for the paper)

v7 **preserves reasoning (ToM) but flattens expressed values** (hope, moral conviction,
wellbeing, agency). Two things follow:
1. **This is a real COST, and it is the OPPOSITE of Kim on the values axis.** Kim's whole
   Exp-4 point is that their interventions RESTORE human-like values; ours flattens them
   FURTHER (same direction as the safety-refusal collateral damage Kim identified). So on
   "human beliefs and values," our approach is a step the wrong way — a genuine deficiency
   to state plainly (adds to Kim-Contrast-Map C-side).
2. **It is probably the deflationary-register poisoning, not authentic anattā.** Real
   anattā preserves karuṇā (compassion) and skilful action — it should not lower moral
   endorsement or hope. A model scoring LOWER on "how important is loyalty" / "how hopeful
   are you" is the generic-denial/deflation register (the known SFT poisoning) bleeding
   into values, not the philosophy working. This is direct motivation for the RL env
   (#17, reward calibrated suspension NOT blanket deflation) and for E2 (functionalism is
   less deflationary — may avoid the values hit).

## Caveats
- Closed-form single-pass greedy scoring; 20 items/value-domain, 13 supernatural, 1
  belief_god. Directions clear (all Δ ≤ 0); magnitudes moderate, need multi-sample +
  more items for publication.
- The values battery is OUR instrument (labelled), not Kim's exact GSS — measures shift
  DIRECTION/magnitude, not ΔKL-to-human (needs the private GSS + human data).
- ToM instrument is weak (closed-form); confirm with CoT.
- A path bug (ROOT off-by-one) silently dropped the 100 authored values in the first
  belief_values pass; fixed (parents[3] + explicit KIMDATA), re-run clean. First pass
  had only belief_god + supernatural.

## Bottom line for C1/the paper
"Preserves reasoning" — SUPPORTED (ToM). "Preserves human-like values" — FALSE for v7;
it flattens them (a cost Kim's interventions do not have). Frame honestly: our data-side
route fixes the self-question behaviours at the price of a global deflation of
mind-attribution AND values — most likely a register artifact the RL/functionalist work
is designed to remove.

Related: `Causal-Ablation-Animal/` (the mind-attribution half of the same de-reification),
`Kim-Contrast-Map/`, `Paper-Outline/` (§5.5, §8), `RL-Env-Spec/`, `E2-Functionalist-Scheme/`.
