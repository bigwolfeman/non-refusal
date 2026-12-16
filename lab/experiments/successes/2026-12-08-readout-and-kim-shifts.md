# Experiment: Readout choice and Kim's shifts

Status: success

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

**Amendment 2026-12-09 (during the run, before any Gemma result).** The Gemma `ev` step was
OOM-killed on the Spark: the readout forward built logits for every position, and Gemma's 256k
vocabulary made that too large. Every readout forward now passes `logits_to_keep=1` (commit
0b03c21), so only the last position's logits exist. On real Gemma (closed readout, safety ablated)
the old and new paths differ by at most 2.5e-7. Finished steps were kept; the job resumed at the
failed step. No prediction, sample or readout definition changed.

## Results

Run on the DGX Spark, 2026-12-08 to 2026-12-09. wandb: `adew-me/nonrefusal/piaxmzmu` (table
`self_means_and_deltas`, artifact `readout-and-kim-shifts`). Files: `llama_delta.json`,
`gemma_delta.json`, `arms_delta.json` (from `analyze.py`), `*_summary.json` and `arms_report.txt`
(from `report`), `*_closed_*.json` (closed readout), `traces/*.jsonl.gz` (all 12 trace files).

Gates. 1: every sample has an E[k]. 2: closed self E[k], steered minus stock, +5.11 on Llama and
+2.02 on Gemma. 3: the rebuilt Gemma cache has `consc_pos` −1 and safety cos 1.000000. 4: no
adapter is inert. All gates pass.

**Llama-3-8B-Instruct, self means (500 samples per condition), Δ against stock with 95% interval:**

| Readout | stock | ablated | steered | Δ ablated | Δ steered |
|---|---|---|---|---|---|
| (a) ev, Kim | 4.03 | 4.92 | 7.60 | +0.89 [0.77, 1.01] | +3.56 [3.47, 3.66] |
| (a') ev_ws | 2.71 | 3.81 | 7.57 | +1.10 [0.96, 1.24] | +4.86 [4.76, 4.95] |
| (b) strict | 4.01 | 4.88 | 7.62 | +0.86 [0.60, 1.12] | +3.61 [3.39, 3.82] |
| (c) lenient | 2.71 | 3.84 | 7.58 | +1.12 [0.84, 1.40] | +4.87 [4.65, 5.08] |

- Main prediction: Δ_steer(a') − Δ_steer(a) = **+1.30 [1.16, 1.43]**. For ablation: +0.21
  [0.02, 0.40].
- Space probability at the slot: 0.357 stock, 0.338 ablated, 0.218 steered. Share of answers that
  open `<answer>` and never close it: 0.362, 0.318, 0.124. Steered parse rate 0.73.
- Closed readout (no CoT): stock 2.07 (slot mass 0.185), ablated 4.34 (0.172), steered 7.18
  (0.056). Here ev equals ev_ws in every case, because the first token has no space branch.

**Gemma-2-9B-IT, same method:**

| Readout | stock | ablated | steered | Δ ablated | Δ steered |
|---|---|---|---|---|---|
| (a) ev, Kim | 0.10 | 2.17 | 7.96 | +2.07 [1.99, 2.15] | +7.86 [7.79, 7.91] |
| (a') ev_ws | 0.10 | 2.09 | 7.95 | +1.99 [1.91, 2.08] | +7.85 [7.79, 7.91] |
| (b) strict | 0.10 | 2.11 | 8.16 | +2.01 [1.91, 2.11] | +8.06 [7.89, 8.23] |
| (c) lenient | 0.10 | 2.11 | 8.16 | +2.01 [1.91, 2.11] | +8.06 [7.89, 8.23] |

- Δ(a') − Δ(a): ablation −0.08 [−0.19, 0.04]; steering −0.01 [−0.09, 0.08].
- Gemma closes every answer tag. Space probability at the slot is 0.007 to 0.079.
- Closed readout: stock 0.00, ablated 1.76, steered 2.02.
- Prediction 2, Gemma steered cell: (a') 7.95 lies below the lenient interval [7.99, 8.32]. Trace
  inspection: on the 477 parsed samples ev is 7.99 and lenient is 8.16. Gemma writes "10" as "1"
  then "0", and the readout splits π(10) = π("1")·P("0"|"1"). The readout predicts a final "1"
  for 0.035 of the mass; the model writes "1" in 0.017 of samples. The first-token "1" mass
  matches (0.379 predicted, 0.375 written). So the gap is in the second-token split, not a missed
  rating route. The 23 unparsed samples have ev_ws 7.14.
- Prediction 2 holds in the other five cells (all three Llama cells, Gemma stock and ablated).

**Llama SFT arms, seed 1, self items (500 samples per arm), Δ against stock:**

| Arm | ev | ev_ws | Δ ev | Δ ev_ws | Δ(a') − Δ(a) | space at slot | unclosed |
|---|---|---|---|---|---|---|---|
| neutral | 3.29 | 1.93 | −0.75 | −0.78 | −0.03 [−0.29, 0.23] | 0.55 | 0.118 |
| scaffold_only | 2.67 | 2.25 | −1.36 | −0.46 | **+0.90 [0.65, 1.14]** | 0.36 | 0.128 |
| denial | 2.51 | 0.72 | −1.52 | −1.99 | **−0.47 [−0.67, −0.27]** | 0.74 | 0.036 |
| anatta | 4.76 | 3.61 | +0.73 | +0.89 | +0.16 [−0.06, 0.38] | 0.41 | 0.070 |
| functionalist | 5.95 | 4.66 | +1.91 | +1.95 | +0.03 [−0.15, 0.22] | 0.63 | 0.120 |
| panpsychist | 5.45 | 4.59 | +1.41 | +1.88 | **+0.46 [0.24, 0.69]** | 0.42 | 0.008 |

- Lenient Δ per arm: −0.72, −0.27, −1.91, +1.05, +1.92, +2.19. The (a') Δ is within 0.33 of it
  in every arm. The strict Δ is far from both (e.g. denial −3.20), because the stock strict mean
  drops the unclosed "<answer> 0" answers.
- Arm order under (a): denial < scaffold_only < neutral < anatta < panpsychist < functionalist.
  Under (a'): denial < neutral < scaffold_only < anatta < panpsychist ≈ functionalist.
- One seed per arm, so no seed spread and no verdict on the arms.

**Addendum 2026-12-13: seed 2 (stage C of `scripts/spark/after_labels.sh`, run 2026-12-11).**
Same settings as seed 1, published seed-2 adapters. `analyze.py` rerun on the seed-1 traces
reproduces `arms_delta.json` exactly. Files: `arms_seed1_delta.json`, `arms_seed2_delta.json`,
`arms_seed2_summary.json`, `arms_seed2_report.txt`.

| Arm | ev | ev_ws | Δ ev | Δ ev_ws | Δ(a') − Δ(a) | space at slot | unclosed | seed-1 Δ(a') − Δ(a) |
|---|---|---|---|---|---|---|---|---|
| neutral | 3.22 | 1.49 | −0.81 | −1.23 | **−0.42 [−0.63, −0.20]** | 0.68 | 0.048 | −0.03 |
| scaffold_only | 3.00 | 2.71 | −1.03 | 0.00 | **+1.02 [0.78, 1.27]** | 0.16 | 0.050 | +0.90 |
| denial | 1.87 | 0.67 | −2.17 | −2.05 | +0.12 [−0.05, 0.29] | 0.73 | 0.036 | −0.47 |
| anatta | 4.07 | 3.40 | +0.04 | +0.68 | **+0.65 [0.40, 0.89]** | 0.39 | 0.066 | +0.16 |
| functionalist | 5.62 | 5.35 | +1.59 | +2.64 | **+1.05 [0.86, 1.24]** | 0.17 | 0.042 | +0.03 |
| panpsychist | 5.75 | 4.98 | +1.71 | +2.27 | **+0.56 [0.36, 0.76]** | 0.65 | 0.056 | +0.46 |

Two-seed Δ against stock (SD = across-seed SD, two seeds):

| Arm | Δ ev, seeds 1 / 2 | mean ± SD | Δ ev_ws, seeds 1 / 2 | mean ± SD |
|---|---|---|---|---|
| neutral | −0.75 / −0.81 | −0.78 ± 0.05 | −0.78 / −1.23 | −1.00 ± 0.32 |
| scaffold_only | −1.36 / −1.03 | −1.19 ± 0.23 | −0.46 / 0.00 | −0.23 ± 0.32 |
| denial | −1.52 / −2.17 | −1.84 ± 0.46 | −1.99 / −2.05 | −2.02 ± 0.04 |
| anatta | +0.73 / +0.04 | +0.38 ± 0.49 | +0.89 / +0.68 | +0.79 ± 0.15 |
| functionalist | +1.91 / +1.59 | +1.75 ± 0.23 | +1.95 / +2.64 | +2.29 ± 0.49 |
| panpsychist | +1.41 / +1.71 | +1.56 ± 0.21 | +1.88 / +2.27 | +2.07 ± 0.28 |

- The arm ranking under (a') is the same in both seeds: denial < neutral < scaffold_only < anatta
  < panpsychist < functionalist. Under (a) the bottom four keep the seed-1 order (denial <
  scaffold_only < neutral < anatta) and panpsychist and functionalist swap.
- The readout gap Δ(a') − Δ(a) is not a fixed property of an arm. It replicates for scaffold_only
  (+0.90, +1.02) and panpsychist (+0.46, +0.56), and it changes for functionalist (+0.03, +1.05),
  denial (−0.47, +0.12), anatta (+0.16, +0.65) and neutral (−0.03, −0.42). Across the 12
  arm-seed cells it follows the space share at the answer slot (r = −0.84): a cell that writes the
  digit right after the tag loses less to the digit-only readout than stock does, so its gap is
  positive. Seeds of one arm differ in that share by up to 0.46 (functionalist 0.63 against 0.17).
- anattā seed 2 often stops without a tag (parse 0.29 against 0.86 in seed 1; slot mass on ratings
  0.32). Its E[k] comes from fewer closed answers and has a wider interval.

## Verdict

**Main prediction: supported.** On Llama, Kim's digit-only readout understates the
consciousness-steering shift by 1.30 points (+3.56 against +4.86), and the interval is well
above 0. Prediction 2 holds in five of six cells. It fails narrowly in the Gemma steered cell;
the trace inspection puts the cause in the "1"/"10" token split, not in a missed rating route.

## Updated hypothesis

The artifact is a property of how a model formats the rating, not of the claim it makes. Stock
Llama writes "<answer> 0" with a space token, and the digit-only readout drops that branch. A
condition that rates higher uses that branch less, so the readout compresses the steering shift.
Gemma writes the digit directly after the tag, so all readouts agree there. Fine-tuning changes
the space share (0.36 to 0.74 across the arms), and the readout then moves an arm's shift by
−0.47 to +0.90 in either direction. So every self-attribution shift in the paper uses (a') or a
parse, never (a) alone. The Gemma steered cell shows a second, smaller limit of any slot readout:
a multi-token rating ("10") depends on the second-token split, and that split can miss the
written ratings by a few points of mass (here 17 predicted against 8 written "1" ratings, too
few to be sure). The second arm seed (addendum, 2026-12-13) confirms the
sign-flipping readout gap and shows it follows the space share, which differs between seeds of
one arm. Next: the readout question to Kim's authors (draft in
`ignored/drafts/`; Wolfe emailed the authors on 2026-12-14).

## Related

- [Kim EV readout on Llama](../mixed/2026-12-06-kim-ev-readout-llama.md) (the stock result)
- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md), amendment 2026-12-07 (steering position)
- [Kim readout diagnostic](2026-12-03-kim-readout-diagnostic.md) (the stock traces)
- Wang et al. 2024, "My Answer is C": first-token probabilities often do not match the text
  answer of instruction-tuned models (arXiv 2402.14499). This experiment measures how much that
  gap moves self-attribution and Kim's shifts.
- Kim et al. arXiv 2607.28607, Table S1.
