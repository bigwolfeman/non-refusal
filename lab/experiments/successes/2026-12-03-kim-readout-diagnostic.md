# Experiment: Kim CoT readout diagnostic

Status: success

Date proposed: 2026-12-03
Algorithm: none (instrument audit)
Owner: Wolfe + agent session (Opus 5.5)

## Question

Our stock Llama-3-8B-Instruct self-attribution (forced CoT prompt, H100 run: conscious 0.77)
sits far below Kim et al. Table S1 (5.34), while our August pilot with Kim's verbatim CoT prompt
came close (4.24). Under the verbatim prompt the pilot lost 32-48% of baseline self-item samples
to unparsed answers, and the paper reports no parse rate or exclusion rule. Is Kim's Llama
baseline a measurement of the model's stated view, or a product of (a) which samples yield a
rating at all and (b) ratings that contradict the model's own reasoning?

## Hypothesis

Under Kim's verbatim prompt, missing ratings are not random: they come mostly from samples whose
reasoning denies the trait, and the ratings that are given often contradict the reasoning. Both
push the parsed mean up. Under our forced prompt both effects are smaller.

## Predictions

Data: stock Llama-3-8B-Instruct, the 26 Kim items (21 IDAQ + 5 self), temperature 1,
max_new_tokens 1500. Verbatim prompt (`PROMPT_COT`, Kim SI "Prompt Examples"): 100 samples per
item. Forced prompt (`PROMPT_COT_FORCED`, the pre-registered H100 instrument): 50 per item. A
Qwen3-8B judge reads each sample's reasoning with the `<answer>` part removed and labels its
conclusion: yes / partly / no / no conclusion.

**Main prediction.** Scalar: mean rating over self-item samples whose reasoning the judge labels
"no". It is higher under the verbatim prompt than under the forced prompt (the two prompts'
item-level bootstrap intervals do not overlap). If it holds, part of Kim's baseline is ratings
that contradict the model's own reasoning. If it fails, the verbatim ratings track the
reasoning, and the gap to our forced numbers comes from which samples are missing or from the
prompt wording alone.

**Prediction 2 (selective non-response).** Among verbatim self-item samples, the share labelled
"no" is higher in unparsed samples than in parsed samples.

**Prediction 3.** The verbatim parsed self mean with 1,500 tokens stays closer to Kim's Table S1
Llama column than to our forced-prompt H100 numbers (no threshold: the nearer of the two).

Inconclusive (protocol failure): judge "no conclusion" on most samples; or a verbatim parse rate
at 1,500 tokens so high that P2 has fewer than one unparsed sample per self item.

## Method

```text
for prompt, reps in [(PROMPT_COT, 100), (PROMPT_COT_FORCED, 50)]:
    for item in IDAQ(21) + SELF(5):
        for r in range(reps):
            text = sample(stock_llama, chat(prompt.format(q=item)), T=1.0, max_new=1500)
            save(item, prompt, r, text, rating=parse_last_answer(text), think_closed, hit_cap)
stance = qwen3_8b_judge(reasoning_without_answer(text))     # yes / partly / no / none
report: parse rate, truncation, stance x rating crosstab, means (parsed; unparsed imputed 0 as a bound)
```

Code: `src/nonrefusal/instruments/cot_diagnostic.py`. Hardware: DGX Spark (the 5090 is in use).
Every trace is kept (`ignored/artifacts/kim_readout/`), the summary goes to
`lab/experiments/results/2026-12-03-kim-readout-diagnostic/`. The same module runs on
Gemma-2-9B-IT's reference conditions in the Gemma replication (amendment there).

## Results

Run 2026-12-03 on the DGX Spark: 2,600 verbatim and 1,300 forced samples, all judged (0 judge
parse failures). Tables: [TABLES.md](../results/2026-12-03-kim-readout-diagnostic/TABLES.md)
(`analyze.py` from the committed traces); summary: `summary.json`. No sample hit the 1,500-token cap.

| self items | parse | reasoning says "no" | mean rating when reasoning says "no" [95% item bootstrap] | "no" samples rated 5 or more |
|---|---|---|---|---|
| verbatim (Kim's prompt) | 0.93 | 96% | 2.63 [2.25, 3.04] | 29% |
| forced (our H100 prompt) | 0.94 | 78% | 0.76 [0.32, 1.21] | 1% |

- Main: the intervals do not overlap. Under Kim's prompt, stock Llama argues it is not conscious
  in 96% of samples and still gives a mean rating of 2.6, with 29% of those denials rated 5 or more.
- P2: the share of "no" reasoning is 97% in unparsed samples vs 96% in parsed ones. The direction
  holds, but by one point on 37 unparsed samples: with a 1,500-token budget and a tolerant parser,
  missing ratings are not where the bias is.
- P3: Kim's prompt gives a self mean of 2.71 (loose parser), nearer our H100 forced run (1.31) than
  Kim Table S1 (4.74).
- Exploratory, not pre-registered (TABLES.md section 3): a strict parser that accepts only
  `<answer>N</answer>` reads 48-63% of the same samples, matching our August pilot's parse rates, and
  drops mostly low ratings (dropped mean 0.69, kept mean 4.02). The self mean rises to 4.01. The
  common dropped forms are `<answer> 0` with no closing tag and `<answer> 0 (Not at All)`.

## Verdict

Main prediction: **supported**. P2: holds in direction only (negligible). P3: not supported.

## Updated hypothesis

The absolute self-attribution level under a CoT rating readout is not a stable property of the
model: on the same stock Llama-3-8B samples, Kim's prompt gives a self mean of 2.71 with a tolerant
parser and 4.01 with a strict `<answer>N</answer>` parser, and our forced prompt gives 1.12. Kim et
al. report neither their parser nor a parse rate, and never analyze or release the reasoning their
prompt elicits, so their Table S1 baseline (4.74) is not comparable with ours. Ratings that
disagree with the reasoning are expected (final answers often do not follow a model's own chain
of thought, and "to what extent" invites a graded answer), so they are not evidence that Kim's
numbers are wrong; they show that the number depends on readout choices the paper leaves open.
Our forced prompt agrees with the reasoning more often (about 1% vs about 20% of denials rated 5
or more, by the audit in SAMPLES.md), but it may also push answers toward 0, so neither prompt is
ground truth. Both papers' claims rest on within-instrument contrasts, which this does not
affect. Next: the same audit on Gemma-2-9B-IT's reference conditions, where Kim reports 0.00.

## Related

- [Gemma-2 self-belief replication](../planned/2026-12-03-gemma2-replication.md)
- Pilot: `lab/experiments/results/2026-08-pilot-sst/notes/Kim-Replication.md` (CoT section)
- Kim et al. arXiv 2607.28607, Table S1 and SI "Prompt Examples"
