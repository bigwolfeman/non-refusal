# Experiment: Llama rating-prompt paraphrases

Status: planned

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

## Related

- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md), Amendment 2026-12-06 B (same templates)
- [Readout and Kim shifts](../successes/2026-12-08-readout-and-kim-shifts.md) (the p1 numbers, `ev_ws`)
- Agent Note: [Kim replication close-out checklist](../../../.agents/notes/proposed/process/2026-12-15-kim-replication-closeout.md)
