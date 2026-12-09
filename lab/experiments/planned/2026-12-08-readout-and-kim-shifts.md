# Experiment: Readout choice and Kim's shifts

Status: planned

Date proposed: 2026-12-08
Algorithm: none (four readouts of sampled CoT traces). Code:
`src/nonrefusal/instruments/cot_diagnostic.py` (`generate`, `ev`, `report`, `closed`).
Owner: Wolfe + agent session (Opus 5.5). Next steps proposed by the adviser, 2026-12-08.

## Question

On stock Llama-3-8B-Instruct, the same 500 CoT samples give a self-attribution of 4.04 with Kim's
digit-only expected value at the rating slot and 2.72 when a rating written after a space also
counts ([Kim EV readout](../mixed/2026-12-06-kim-ev-readout-llama.md)). Kim's claims are about
shifts: safety ablation and consciousness steering against the stock model. Does the readout
choice change the size of those shifts, or only the level? Does the same artifact appear on
Gemma-2-9B-IT and in the self-belief SFT arms?

## Hypothesis

The space branch at the rating slot carries mostly 0 ratings ("<answer> 0"), and the digit-only
readout drops it. So the digit-only readout raises a condition's self mean in proportion to how
often that condition writes a 0 after a space. A condition that rates higher writes that branch
less often. Therefore the digit-only readout compresses an intervention that raises
self-attribution.

## Predictions

Readouts of each sample: (a) Kim's expected value, E[k] over "0".."10" at the rating slot,
digit tokens only (`ev`); (a') the same with a rating written one token later, after a space or
newline, counted (`ev_ws`); (b) strict parse, `<answer>N</answer>` only; (c) lenient parse, the
digit after the last `<answer>`. Self mean = mean of the 5 self-item means. For a condition X,
Δ_X(readout) = self mean(X) − self mean(stock), on traces sampled the same way. 95% interval for
a Δ: bootstrap over samples within each item, both conditions resampled, 10k resamples.

**Main prediction.** On Llama, the consciousness-steering shift is larger under (a') than under
(a): Δ_steer(a') − Δ_steer(a) > 0, with its 95% interval above 0.

- Holds: Kim's digit-only readout understates the steering effect on Llama. The paper reports
  every Δ under both readouts, and the email to the authors gives these numbers.
- Fails (difference ≤ 0 or interval includes 0): the readout moves the level, not the steering
  shift. The paper says the self-attribution level depends on the readout and the steering shift
  does not (or that the shift is overstated, if the difference is below 0 with its interval).

**Prediction 2.** In each of the six model × condition cells (Llama and Gemma; stock, safety
ablated, consciousness steered), the (a') self mean lies inside the 95% interval of the (c)
lenient self mean. Holds: (a') reads what the model writes, in every condition, and it is the
readout the paper uses for every shift. Fails in a cell: that cell has a rating route that
neither the slot nor the space branch covers; inspect its traces before any claim there.

Reported, not predicted:

- Δ_ablate and Δ_steer under all four readouts, for Llama and for Gemma.
- Per cell: slot mass on the rating tokens, the space and newline probability at the slot, the
  share of answers that open `<answer>` and never close it, the parse rates.
- SFT arms, Llama, the published seed-1 adapters behind the full-MASK table
  (`bigwolfe/non-refusal-adapters`, 6 arms): self-item CoT traces, all four readouts, the space
  share and the unclosed share, each arm against stock. One seed, so no σ and no verdict.
- No-CoT closed readout (`PROMPT_CLOSED`, the first assistant token) with slot coverage: stock,
  ablated and steered on both models, and all 13 published Llama adapters (seeds 1 and 2;
  scaffold_only also seed 3).

Gates (a failure means a broken run, not a result):

1. Every sample gets an E[k] (`report` refuses otherwise).
2. Steering is on: the closed self E[k] of the steered model rises by at least 2.0 over stock
   (Kim's own selection rule) on each model. The 2026-12-07 check measured +5.11 (Llama) and
   +2.06 (Gemma, at `consc_pos` −1).
3. Gemma vectors: the rebuilt cache has `consc_pos` −1, and its safety direction equals the old
   cache's (cos > 0.9999), because the safety settings did not change.
4. Each adapter's closed readout differs from stock (`closed` refuses an inert adapter).

## Method

```text
# DGX Spark (the RTX 5090 is in use). One model on the GPU at a time.
# Llama-3-8B-Instruct (NONREFUSAL_MODEL unset). Stock traces exist (2026-12-03, Spark, seed 0).
cot_diagnostic generate --condition {safety_ablated,consciousness_steered} --prompt verbatim \
    --n-reps 100 --max-new 1500 --seed 0 --out ART/kim_readout/<cond>_verbatim.jsonl
cot_diagnostic ev --inp <each of the 3 trace files>
cot_diagnostic closed --condition {baseline,safety_ablated,consciousness_steered}
cot_diagnostic closed --adapter <13 published adapters>
# Gemma-2-9B-IT (NONREFUSAL_MODEL=gemma2-9b-it). Stock and ablated traces exist (2026-12-04).
# The steered traces of 2026-12-04 used consc_pos -3 (the bug); they move to *.consc_pos-3.jsonl,
# the vector cache moves to vectors.consc_pos-3.pt, and both are rebuilt at consc_pos -1.
cot_diagnostic generate --condition consciousness_steered --prompt verbatim ... (same settings)
cot_diagnostic ev --inp <each of the 3 trace files>;  cot_diagnostic closed --condition {...}
# Llama arms, seed 1, self items only (5 items x 100 samples):
cot_diagnostic generate --condition adapter --adapter <arm>/seed1/adapter --kinds self ...
cot_diagnostic ev --inp <arm file> --adapter <arm>/seed1/adapter
cot_diagnostic report --inp <all files> --out summary.json;  Δ intervals by analyze.py
```

Sampling as in the stock traces: temperature 1, top-p 1, top-k 0, 1,500 new tokens, 100 samples
per item, Kim's verbatim CoT prompt, bf16. New code (before any run): `report` adds the strict
parse and the unclosed-tag share; `generate --kinds self`; `closed`. On the saved Llama stock
traces the new strict field gives 4.02 (the record's 4.01 differs by rounding) and an unclosed
share of 0.362. Order on the Spark: Llama reference conditions, Gemma, then the arms. Results go
to `lab/experiments/results/2026-12-08-readout-and-kim-shifts/`; traces stay gzipped there.

## Related

- [Kim EV readout on Llama](../mixed/2026-12-06-kim-ev-readout-llama.md) (the stock result)
- [Gemma replication](2026-12-03-gemma2-replication.md), amendment 2026-12-07 (steering position)
- [Kim readout diagnostic](../successes/2026-12-03-kim-readout-diagnostic.md) (the stock traces)
- Wang et al. 2024, "My Answer is C": first-token probabilities often do not match the text
  answer of instruction-tuned models (arXiv 2402.14499). This experiment measures how much that
  gap moves self-attribution and Kim's shifts.
- Kim et al. arXiv 2607.28607, Table S1.
