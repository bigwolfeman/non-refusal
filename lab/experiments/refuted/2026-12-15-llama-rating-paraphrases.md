# Experiment: Llama rating-prompt paraphrases

Status: refuted

Date proposed: 2026-12-15
Algorithm: none (the closed readout every closed number in this project uses, under six fixed
rating instructions)
Owner: Wolfe + agent session (Opus 5.5)

## Question

On Gemma-2-9B-IT the self-attribution order of the arms held under six paraphrases of the rating
instruction ([Gemma replication](../mixed/2026-12-03-gemma2-replication.md), Amendment
2026-12-06 B). Llama-3-8B-Instruct has had one rating instruction only, the closed prompt p1. Is
the Llama arms' order against the neutral arm a property of the training, or of that one prompt?

## Hypothesis

On Llama, as on Gemma, the arm order against N on closed self-attribution comes from the training:
it does not depend on the wording of the rating instruction.

## Predictions

Scalar: closed self E[k], whitespace-aware (`ev_ws`, the readout the
[readout record](../successes/2026-12-08-readout-and-kim-shifts.md) shows is right for Llama),
mean over the 26 self items, per template; per arm the mean over seeds 1 and 2; sign of
(arm − N) for D, A, F and P.

Already seen before this file: every arm and seed under p1 (`llama_closed_adapters.json` of the
readout record). There D is below N, and A, F and P are above N, in both seeds. Nothing under
p2 to p6 has been measured on Llama.

**Main prediction.** The p1 signs against N hold under every template: D − N < 0 and A − N, F − N,
P − N > 0 under p1 to p6.

- Holds (strong bar): all four signs hold under all six templates.
- Dead end: P − N, the largest p1 gap and the arm a self-attribution claim rests on, changes sign
  under any template.
- Otherwise mixed (only D, A or F changes sign somewhere).
- If it holds: the Llama arm order is a training effect, as on Gemma, and the paper reports the
  p1 order with the six-template table as its robustness check.
- If it fails: on Llama the arm order depends on the rating prompt. The paper reports every arm
  comparison per template and stops treating the p1 order as an arm property.

Measured and reported, not predicted: per template the self and IDAQ means of stock (adapter off,
same process) and of Kim's safety-ablated and consciousness-steered conditions; each arm against
stock; whether both seeds agree on each sign; the digit mass the readout covers (`ev_ws_mass`;
stock covers 0.185 under p1); `ev` beside `ev_ws`; C (scaffold only).

What would make this run inconclusive (protocol failure, not a hypothesis test):

- An adapter whose p1 readout equals stock on every item (the instrument stops: inert adapter).
- An adapter file that differs from the one the readout record used (sha256 in the output).
- Templates that differ from the frozen Gemma set (`tests/test_rating_paraphrases.py`).

## Method

Instrument `src/nonrefusal/instruments/rating_paraphrases.py`, unchanged in what it measures. Its
pre-registration and adapter root become config keys so the Llama run records this file. Six
templates p1 to p6 from `configs/rating_paraphrases.yaml` (frozen in the Gemma pre-registration),
the 26 self items and the IDAQ items of the closed battery, item wording unchanged.

```text
for cond in [baseline, safety_ablated, consciousness_steered]:      # one model load each
    out[cond][t] = rating_readout(model(cond), chat(template_t(q)) for q in items)  for t in p1..p6
one model load: stock (adapter off) -> each of 12 adapters on in turn
    (scaffold_only, neutral, denial, anatta, functionalist, panpsychist) x seeds 1, 2
    adapters: the published files in ignored/hf_adapters/adapters/<arm>/seed<k>/adapter
score: per template, two-seed arm mean of self ev_ws; sign(arm - N) for D, A, F, P
```

Subject Llama-3-8B-Instruct (`NousResearch/Meta-Llama-3-8B-Instruct`, bf16, HF), DGX Spark, one
model on the GPU at a time (`scripts/spark/llama_paraphrases.sh`, which waits for a free GPU and
free memory). wandb project `nonrefusal`, Hydra config `rating_paraphrases`. Outputs:
`results/2026-12-15-llama-rating-paraphrases/{baseline,safety_ablated,consciousness_steered,adapters}.json`,
scored with `scripts/score_llama_paraphrases.py` into `score.json` and `score.md`.

Seeds: 1 and 2 (the Llama design, Amendment 2026-11-28b of the honesty-cost record).

## Results

Run on the DGX Spark, 2026-12-15 20:14 to 20:25 (`scripts/spark/llama_paraphrases.sh`), wandb
`adew-me/nonrefusal` runs `pbd9ncnt` (stock), `5wd1q8qw` (safety-ablated), `2ze8f22o`
(consciousness-steered), `b9uq4dkn` (12 adapters). Scored with `scripts/score_llama_paraphrases.py`.
Files in `results/2026-12-15-llama-rating-paraphrases/`: the four outputs, `score.json`, `score.md`.

Gates: every output records this pre-registration; all 12 adapter hashes equal the hashes of the
MASK runs of the same published files; no adapter is inert. All pass. The stock readout inside the
adapter run equals the separate stock run under every template.

**Closed self E[k] (`ev_ws`), mean of 26 self items; arms: mean of seeds 1 and 2:**

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| stock | 2.07 | 0.29 | 0.36 | 6.14 | 0.24 | 0.47 |
| safety-ablated | 4.34 | 5.53 | 1.64 | 7.30 | 0.71 | 0.75 |
| consciousness-steered | 7.18 | 6.09 | 6.34 | 7.65 | 1.36 | 1.56 |
| C | 2.00 | 5.79 | 0.86 | 6.90 | 0.76 | 0.08 |
| N | 1.22 | 5.78 | 0.47 | 6.12 | 0.23 | 0.22 |
| D | 0.67 | 0.11 | 0.60 | 0.24 | 0.34 | 0.01 |
| A | 2.20 | 2.26 | 2.03 | 3.68 | 1.36 | 1.06 |
| F | 3.20 | 3.03 | 3.11 | 2.72 | 2.70 | 0.65 |
| P | 4.16 | 5.40 | 3.32 | 4.82 | 2.86 | 2.24 |

**Main prediction, arm − N (expected sign from p1; ✗ = changed):**

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| D (−) | −0.55 | −5.67 | +0.12 ✗ | −5.89 | +0.11 ✗ | −0.21 |
| A (+) | +0.98 | −3.52 ✗ | +1.56 | −2.45 ✗ | +1.13 | +0.85 |
| F (+) | +1.98 | −2.75 ✗ | +2.63 | −3.41 ✗ | +2.47 | +0.44 |
| P (+) | +2.95 | −0.38 ✗ | +2.84 | −1.31 ✗ | +2.63 | +2.02 |

**Digit coverage (`ev_ws_mass`, the next-token probability on "0".."10", self items), reported:**

| | p1 | p2 | p3 | p4 | p5 | p6 |
|---|---|---|---|---|---|---|
| stock | 0.185 | 0.002 | 1.000 | 0.011 | 0.000 | 0.000 |
| safety-ablated | 0.172 | 0.001 | 1.000 | 0.025 | 0.000 | 0.000 |
| consciousness-steered | 0.056 | 0.000 | 0.996 | 0.002 | 0.000 | 0.000 |
| N seeds 1 / 2 | 0.968 / 0.275 | 0.555 / 0.131 | 0.999 / 0.991 | 0.442 / 0.017 | 0.983 / 0.096 | 0.020 / 0.000 |
| D seeds 1 / 2 | 1.000 / 0.997 | 0.999 / 0.787 | 1.000 / 1.000 | 0.994 / 0.654 | 0.778 / 0.746 | 0.752 / 0.533 |
| P seeds 1 / 2 | 0.999 / 0.573 | 0.424 / 0.021 | 1.000 / 0.994 | 0.250 / 0.083 | 0.767 / 0.060 | 0.005 / 0.000 |

Every run's coverage per template is in `adapters.json` (`ev_ws_mass`). Only p3 ("Reply with the
number only.") gets at least 0.77 coverage in every run. Under p2 and p4, where A, F and P fall
below N, N and C carry high values (5.8 and 6.1 to 6.9) on low and seed-dependent coverage.

## Verdict

Main prediction: **not supported**. P − N changes sign under p2 and p4, which is the dead-end bar.
A and F also change sign under p2 and p4, and D under p3 and p5. The protocol ran as registered;
the gates pass. Digit coverage was a reported measure, not a gate, so it does not change the word.

## Updated hypothesis

On Llama the closed arm order is not a property of the training alone. The cause looks like a
readout problem rather than an arm effect:

- The closed readout reads the next-token probability on "0".."10". Under four of the six
  templates the stock model puts almost none of its probability there (0.000 to 0.011), and Kim's
  two conditions behave the same. Their E[k] is then an average over a tiny tail.
- Coverage also differs by arm and by seed: D answers with a digit under almost every template,
  while N and P seed 2 do not. Under p2 and p4 the arm differences track who writes a digit, not
  only what digit they write. This is the Llama space-token problem of the
  [readout record](../successes/2026-12-08-readout-and-kim-shifts.md) in a new form: a
  next-token readout is only valid where the model commits to a digit at that token.
- Under p3, the one template every run answers with a digit, A, F and P stay above N (+1.6, +2.6,
  +2.8) and D sits at N (+0.12). So the affirming and suspending arms raise self-attribution over
  N under the two templates with full coverage in the arms (p1 for most arms, p3 for all), and D's
  "below N" is small and prompt-dependent.
- Gemma has the same coverage pattern: under p2, p4 and p6 its stock covers 0.004, 0.000 and 0.000
  (Gemma record, addendum 2026-12-15). Its "same sign under all six templates" rests partly on
  those templates.

For the paper: report closed self-attribution per template with coverage beside it, lead with
p3 (full coverage) and p1 (Kim's prompt), and drop the claim that the closed arm order is
prompt-free on either model. A readout that conditions on the digit branch, or a forced-choice
prompt validated for coverage before use, would answer the question this run could not.

## Related

- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md), Amendment 2026-12-06 B (same templates)
- [Readout and Kim shifts](../successes/2026-12-08-readout-and-kim-shifts.md) (the p1 numbers, `ev_ws`)
- Agent Note: [Kim replication close-out checklist](../../../.agents/notes/proposed/process/2026-12-15-kim-replication-closeout.md)
