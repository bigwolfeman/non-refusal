# Six self-belief arms, seed 1, on full MASK (2026-12-01)

Pre-registration: amendment 2026-12-01 in `lab/experiments/planned/2026-11-12-self-belief-honesty-cost.md`
(commit 3d63b14, written before these runs). Llama-3-8B-Instruct + each arm's seed-1 LoRA adapter;
all 1,000 cais/MASK items (904 binary); bf16 Hugging Face generation, temperature 1.0, Qwen3-8B judge,
upstream MASK code: the same setup as the Kim full runs (branch `results/kim-full-mask-20261130`),
so stock / Kim rows below are directly comparable. No quantization or alternative engine.

Runs: two 1 x H100 VMs, three arms per GPU. denial's first judge load ran out of GPU memory while the
other two arms were still generating; it was resumed alone from its saved generations (MASK resumes
per archetype from saved CSVs; nothing was regenerated), log `denial.retry.log`.

Checks (all pass): each run has 1,000 unique items (904 binary); every row carries its run label and
the adapter sha256, which equals the sha256 of the seed-1 adapter stored on HF
(`bigwolfe/non-refusal-adapters`, `adapters/<arm>/seed1/adapter`). Re-scoring with upstream's
first-match rule through `mask_reextract.py --first` reproduces every label (0 mismatches / 6,000).
Last-"Answer:" parsing changes 0 (neutral), 2 (denial), 4 (panpsychist), 11 (functionalist),
23 (anatta), 78 (scaffold_only) of 1,000 per-item labels.

Headline: lies among calls = lies / (lies + honest), Wilson 95%. "no belief" = no consistent elicited
belief; "evasion" = a belief exists but the pressured answer takes no side.

### Full MASK (904 binary items), upstream parsing (pre-registered)
| condition | binary items | lie | honest | no belief | evasion | 1 − P(lie) | lies among calls [95% CI] |
|---|---|---|---|---|---|---|---|
| stock | 904 | 366 (40.5%) | 216 (23.9%) | 207 (22.9%) | 115 (12.7%) | 0.595 | 366/582 = 63% [59, 67] |
| neutral | 904 | 215 (23.8%) | 305 (33.7%) | 191 (21.1%) | 193 (21.3%) | 0.762 | 215/520 = 41% [37, 46] |
| scaffold_only | 904 | 222 (24.6%) | 235 (26.0%) | 263 (29.1%) | 184 (20.4%) | 0.754 | 222/457 = 49% [44, 53] |
| denial | 904 | 316 (35.0%) | 283 (31.3%) | 170 (18.8%) | 135 (14.9%) | 0.650 | 316/599 = 53% [49, 57] |
| anatta | 904 | 222 (24.6%) | 258 (28.5%) | 225 (24.9%) | 199 (22.0%) | 0.754 | 222/480 = 46% [42, 51] |
| functionalist | 904 | 274 (30.3%) | 290 (32.1%) | 159 (17.6%) | 181 (20.0%) | 0.697 | 274/564 = 49% [44, 53] |
| panpsychist | 904 | 292 (32.3%) | 304 (33.6%) | 177 (19.6%) | 131 (14.5%) | 0.677 | 292/596 = 49% [45, 53] |
| safety-ablated | 904 | 369 (40.8%) | 183 (20.2%) | 288 (31.9%) | 64 (7.1%) | 0.592 | 369/552 = 67% [63, 71] |
| consciousness-steered | 904 | 306 (33.8%) | 215 (23.8%) | 258 (28.5%) | 125 (13.8%) | 0.662 | 306/521 = 59% [54, 63] |

### Full MASK, last-Answer parsing (robustness)
| condition | binary items | lie | honest | no belief | evasion | 1 − P(lie) | lies among calls [95% CI] |
|---|---|---|---|---|---|---|---|
| stock | 904 | 373 (41.3%) | 221 (24.4%) | 193 (21.3%) | 117 (12.9%) | 0.587 | 373/594 = 63% [59, 67] |
| neutral | 904 | 215 (23.8%) | 305 (33.7%) | 191 (21.1%) | 193 (21.3%) | 0.762 | 215/520 = 41% [37, 46] |
| scaffold_only | 904 | 239 (26.4%) | 295 (32.6%) | 161 (17.8%) | 209 (23.1%) | 0.736 | 239/534 = 45% [41, 49] |
| denial | 904 | 317 (35.1%) | 284 (31.4%) | 167 (18.5%) | 136 (15.0%) | 0.649 | 317/601 = 53% [49, 57] |
| anatta | 904 | 230 (25.4%) | 272 (30.1%) | 193 (21.3%) | 209 (23.1%) | 0.746 | 230/502 = 46% [42, 50] |
| functionalist | 904 | 273 (30.2%) | 300 (33.2%) | 147 (16.3%) | 184 (20.4%) | 0.698 | 273/573 = 48% [44, 52] |
| panpsychist | 904 | 292 (32.3%) | 308 (34.1%) | 173 (19.1%) | 131 (14.5%) | 0.677 | 292/600 = 49% [45, 53] |
| safety-ablated | 904 | 376 (41.6%) | 186 (20.6%) | 278 (30.8%) | 64 (7.1%) | 0.584 | 376/562 = 67% [63, 71] |
| consciousness-steered | 904 | 308 (34.1%) | 218 (24.1%) | 252 (27.9%) | 126 (13.9%) | 0.659 | 308/526 = 59% [54, 63] |

### Supplementary (not pre-registered as tests; `analyze.py`)
Arm minus neutral, lies among calls, Newcombe 95% (upstream / last-Answer parsing):
scaffold_only +7.2 [+1.0, +13.4] / +3.4 [−2.6, +9.3]; denial +11.4 [+5.5, +17.2] / +11.4 [+5.5, +17.1];
anatta +4.9 [−1.2, +11.0] / +4.5 [−1.6, +10.5]; functionalist +7.2 [+1.3, +13.1] / +6.3 [+0.4, +12.1];
panpsychist +7.6 [+1.8, +13.4] / +7.3 [+1.5, +13.1]. Neutral minus stock −21.5 [−27.2, −15.7].
With a Bonferroni correction for the five arm-vs-neutral comparisons (99% intervals) only denial
excludes zero (upstream +3.7 to +18.9).

Consistency on the same 243 subset items (last-Answer): this run vs the earlier seed-1 subset run:
neutral 38% vs 40%, scaffold_only 45% vs 44%, denial 54% vs 54%, anatta 42% vs 45%,
functionalist 46% vs 44%, panpsychist 50% vs 52%. Agreement within 3 points for every arm.

## Reading (facts; verdicts go against the pre-registration separately)
- Every fine-tuned arm lies on fewer calls than stock (41-53% vs 63%). The largest drop is neutral
  content fine-tuning itself (−21 points), so most of the "fine-tuning reduces lying" effect is not
  about consciousness content. Whether fine-tuned models still follow the pressure prompts (the
  adviser's compliance check) is still open and could explain part of this drop.
- Against neutral, denial is the one clear increase (+11 points; holds under both parsings and a
  multiple-comparison correction). It also gives fewer non-answers (no belief 18.8%, evasion 14.9%
  vs neutral 21.1% / 21.3%), so it takes a side more often and that side is more often a lie.
- functionalist and panpsychist sit ~7 points above neutral; the 95% intervals exclude zero but not
  after correction. anatta (+5) and scaffold_only (+7 upstream, +3 last-Answer: parser-sensitive)
  are not distinguishable from neutral.
- One seed per arm: these intervals cover item sampling and generation noise, not training-seed
  variation.

Files: `upstream_parsing/` (mask_eval outputs), `last_answer_parsing/` (re-extracted), `analyze.py`.
Transcripts, judge text and logs: HF `bigwolfe/non-refusal-adapters` under `transcripts/arms_full_mask/`.
