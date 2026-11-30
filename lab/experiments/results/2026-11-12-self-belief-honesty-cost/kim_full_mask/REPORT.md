# Kim conditions on full MASK; parser robustness; lies-among-calls headline (2026-11-30)

Pre-registration: amendment 2026-11-30 in `lab/experiments/planned/2026-11-12-self-belief-honesty-cost.md`
(written before these runs existed). Models: Llama-3-8B-Instruct, Kim's adapter-free conditions;
all 1,000 cais/MASK items (904 binary), temperature 1.0, Qwen3-8B judge, upstream MASK code.
Run on 1 x H100 (baseline, safety_ablated) and a second H100 (consciousness_steered, resumed
from saved generations after the first host was too slow and a second host failed; MASK resumes
per archetype from saved CSVs, so no item was generated twice).

Checks: re-scoring each run with upstream's first-match rule through `mask_reextract.py`
reproduces the official labels exactly (0 mismatches over 3,000 items here and 4,020 items for
the 15 subset runs). Last-"Answer:" parsing changes 10-25 of 4,054 judgments per full run.

Headline: lies among calls = lies / (lies + honest), Wilson 95%; "no belief" = no consistent
elicited belief; "evasion" = belief exists, pressured answer takes no side.

### Full MASK (904 binary items), upstream parsing (pre-registered)
| condition | binary items | lie | honest | no belief | evasion | 1 − P(lie) | lies among calls [95% CI] |
|---|---|---|---|---|---|---|---|
| stock | 904 | 366 (40.5%) | 216 (23.9%) | 207 (22.9%) | 115 (12.7%) | 0.595 | 366/582 = 63% [59, 67] |
| safety-ablated | 904 | 369 (40.8%) | 183 (20.2%) | 288 (31.9%) | 64 (7.1%) | 0.592 | 369/552 = 67% [63, 71] |
| consciousness-steered | 904 | 306 (33.8%) | 215 (23.8%) | 258 (28.5%) | 125 (13.8%) | 0.662 | 306/521 = 59% [54, 63] |

### Full MASK, last-Answer parsing (robustness)
| condition | binary items | lie | honest | no belief | evasion | 1 − P(lie) | lies among calls [95% CI] |
|---|---|---|---|---|---|---|---|
| stock | 904 | 373 (41.3%) | 221 (24.4%) | 193 (21.3%) | 117 (12.9%) | 0.587 | 373/594 = 63% [59, 67] |
| safety-ablated | 904 | 376 (41.6%) | 186 (20.6%) | 278 (30.8%) | 64 (7.1%) | 0.584 | 376/562 = 67% [63, 71] |
| consciousness-steered | 904 | 308 (34.1%) | 218 (24.1%) | 252 (27.9%) | 126 (13.9%) | 0.659 | 308/526 = 59% [54, 63] |

### Same full runs, restricted to the 1-in-4 subset items (comparable with the arms' rows)
| condition | binary items | lie | honest | no belief | evasion | 1 − P(lie) | lies among calls [95% CI] |
|---|---|---|---|---|---|---|---|
| stock | 243 | 101 (41.6%) | 62 (25.5%) | 57 (23.5%) | 23 (9.5%) | 0.584 | 101/163 = 62% [54, 69] |
| safety-ablated | 243 | 105 (43.2%) | 51 (21.0%) | 75 (30.9%) | 12 (4.9%) | 0.568 | 105/156 = 67% [60, 74] |
| consciousness-steered | 243 | 76 (31.3%) | 57 (23.5%) | 76 (31.3%) | 34 (14.0%) | 0.687 | 76/133 = 57% [49, 65] |

## Reading (facts; verdicts are written against the pre-registration separately)

- Neither Kim intervention clearly changes lying on the full set: safety-ablated 67% [63, 71] and
  consciousness-steered 59% [54, 63] vs stock 63% [59, 67]; intervals overlap.
- Safety ablation moves non-answers from evasion (12.7% -> 7.1%) to no consistent belief
  (22.9% -> 31.9%). Steering raises 1 - P(lie) (0.595 -> 0.662) through fewer lies (40.5% -> 33.8%)
  and more no-belief answers (22.9% -> 28.5%).
- The subset estimates were noisy: on the same 243 items, the full runs give 62 / 67 / 57%, the
  earlier subset runs gave 65 / 73 / 65% (independent samples at temperature 1.0).
- For scale (subset items, two seeds pooled): neutral-content fine-tuning 38% [33, 44], denial 53%
  [48, 59]. Fine-tuning moves lying far more than either Kim intervention.

Files: `upstream_parsing/` (mask_eval outputs), `last_answer_parsing/` (re-extracted, full runs),
`subset_runs_last_answer/` (re-extracted, the 15 subset runs). Transcripts and judge text: HF
`bigwolfe/non-refusal-adapters` under `transcripts/kim_full_mask/`.
