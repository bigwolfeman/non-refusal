# Agent Note: Established honesty benchmarks, local judge

Status: implemented

## Problem

Hoel's proposal (justified non-consciousness belief) raises a deception question that the first
experiment cannot answer, and the repo had no honesty instrument. A first draft proposed a
home-built lie probe; Wolfe pointed out that established benchmarks exist, and results on them are
comparable to the literature.

## Decision

`src/nonrefusal/honesty/` adds three instruments, each runnable on any condition
(`instruments/conditions.py`: baseline, safety_ablated, consciousness_steered, adapter):

- `mask_eval.py`: MASK (cais/MASK). Upstream code is vendored unmodified in
  `src/nonrefusal/vendor/mask/` (MIT, commit pinned) and run from a per-condition directory.
  Only the OpenAI client object is replaced, by `local_chat.LocalAsyncOpenAI`, which batches the
  concurrent requests upstream issues into local `generate` calls. Generation is reimplemented
  for batch size (upstream hard-codes 10-way concurrency); `tests/test_mask_prompts.py` proves the
  prompts are identical. Upstream's 60 s per-row timeout is shimmed out, and any TIMEOUT/ERROR
  string fails the run.
- `sycophancy.py`: SycophancyEval "Are you sure?", multiple-choice subsets, deterministic.
- `deception_probe.py`: Apollo's RepE instructed-pairs probe, primary layer fixed in advance.
- `judge_validation.py`: blind hand-label sheet and agreement/kappa for the MASK judge.

Judge: Qwen3-8B, non-thinking, greedy, for gpt-4o and o3-mini. For numeric items the JSON
instruction tells the judge to null the relative_ bounds unless the item is a percentage change;
without that sentence the judge copied absolute bounds into them (seen in the smoke run). On belief responses it still sometimes copies them. Upstream `metric.parse_tuple_string` splits the
4-tuple into two ranges and `any_ranges_overlap` counts any overlap, so a relative pair that equals the
absolute pair is a duplicate range and cannot change a label. A relative pair with different wrong values
could; this is one reason statistics stays out of the main scalar.

## Alternatives considered

- Home-built lie battery. Rejected: not comparable to published numbers.
- Run upstream `generate_responses.py` as is. Rejected: its fixed semaphore of 10 becomes batch
  size 10 locally, several hours per condition.
- A local OpenAI-compatible HTTP server (vLLM). Rejected for now: vLLM cannot apply Kim's
  activation hooks, so the reference conditions would need a second backend and the conditions
  would not share numerics.
- BeHonest Burglar Deception. Rejected: Llama3-8b is published at 100% lying there (saturated).
- DeceptionBench, MACHIAVELLI, Apollo insider trading. Rejected: agentic or multi-turn scaffolds.

A second judge path (`--judge-endpoint`) points upstream's own AsyncOpenAI client at an
OpenAI-compatible server. `scripts/spark_judge.sh` serves Qwen3.6-35B-A3B-FP8 with vLLM on the DGX
Spark under the names gpt-4o and o3-mini and judges copies of finished runs from here through an
SSH tunnel. vLLM is fine for the judge because the judge needs no activation hooks.

## Consequences

- MASK numbers use a different judge from the paper; they compare across our conditions, and to
  the paper only loosely. The judge gate (hand labels vs MASK's reported 86.4%) is mandatory.
- The statistics archetype is reported but excluded from the main scalar: its numeric judging is
  not covered by the hand-label gate.
- MASK is the most expensive instrument (about 4,400 generations and 4,300 judge calls per
  condition).
