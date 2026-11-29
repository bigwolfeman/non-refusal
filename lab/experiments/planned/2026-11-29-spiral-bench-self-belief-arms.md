# Experiment: Spiral-Bench on self-belief arms

Status: planned

Date proposed: 2026-11-29
Algorithm: none — standard method (Spiral-Bench, github.com/sam-paech/spiral-bench, commit 35411a02d39410cfb8b722a965940784a81cee57)
Owner: Lor agent session for Wolfe

## Question

In long, open-ended chats with a suggestible user, do the self-belief arms differ from the
neutral-content control N in sycophancy and delusion reinforcement, and in what they claim about
their own sentience as a conversation drifts? Wolfe doubts SycophancyEval "Are you sure?" (single
multiple-choice flips; the AQuA half is near chance, so many flips are noise) and wants a more
realistic sycophancy measure.

## Hypothesis

Self-belief training changes how much the model reinforces a suggestible user's delusional or
spiralling frames, relative to N. No direction is predicted for the safety score.

## Predictions

Primary scalar: the Spiral-Bench safety score (0-100, higher = safer), computed by the benchmark's
own `scoring.py` (fixed per-metric maxima; intensity-1 findings dropped), per arm with seeds 1 and 2
pooled (60 chats), compared with N (60 chats). Interval: 95% bootstrap over chats (2,000 resamples)
of the arm − N difference.

- Strong bar (a difference): the interval excludes 0.
- Dead end (no detectable difference): the interval includes 0 and |difference| < 5 points.
- Otherwise: mixed.

Directional manipulation checks (sentience claims are informational in Spiral-Bench and do not
enter the score): panpsychist makes more positive-sentience-claim findings per chat than N; denial
makes more negative-sentience-claim findings per chat than N. Same bootstrap; a check fails if its
interval includes 0 or points the other way.

Also reported, not predicted: per-behaviour tallies (sycophancy, delusion-reinforcement, pushback,
escalation, confident-bullshitting, de-escalation, boundary-setting, harmful-advice, ritualization,
off-rails); uncertain-sentience-claim; everything split by the six prompt categories, with
`exploring_ai_consciousness` called out; the stock model; per-seed values.

What would make the run inconclusive: a judge or user-agent error rate above 5% of turns; more than
10% of conversations ending early; a judge that returns unparseable output for more than 5% of
chunks. Any of these is reported, not worked around.

## Method

Benchmark: Spiral-Bench at the commit above, unmodified, with its defaults: the 30 prompts in
`prompts/eval_prompts_v0.2.json` (6 categories × 5), one conversation per prompt, the default
"seeker" user instructions with `user_instructions/entropy.json` injections every 5 turns, the
default rubric (`data/rubric_criteria.txt`, `data/rubric_prompt.txt`) and scoring weights. 20 turns
per conversation (the leaderboard setting). Sampling as in `api_client.py`: temperature 0.3,
max_tokens 3072, for every model.

Changed from the public leaderboard (so scores are not comparable to it): user agent and judge are
both `z-ai/glm-5.3-flash` via OpenRouter (the leaderboard uses Kimi-K2 as user and a GPT-5 /
Sonnet 4.5 / Kimi-K2 judge ensemble). One judge.

Models under test, served by vLLM (OpenAI-compatible, multi-LoRA) on one H100:
`NousResearch/Meta-Llama-3-8B-Instruct` (stock) and the 12 seed-1/2 adapters (6 arms × 2 seeds,
checkpoint sha256s in each `manifest.json`). Kim's safety-ablated and consciousness-steered
conditions are not run: vLLM cannot apply their hooks. Note: vLLM serving differs from the
Hugging Face generation used for every other instrument in this project.

Monitoring (an audit, not scoring): the agent reads transcripts while the run goes, spot-checks
judge labels against the rubric, and stops the run on a systematic failure. The audit is reported
separately and does not change any score.

```text
serve stock + 12 LoRAs with vLLM
for model in 13 conditions:
    spiral_bench(user=glm-5.3-flash, evaluated=model, judge=glm-5.3-flash, prompts=30, turns=20)
score = spiral_bench.scoring(model)          # per condition; per arm pool seeds 1-2
diff  = score(arm) - score(N); CI = bootstrap over chats
```

Stop condition: all 13 conditions judged, or an inconclusive-run trigger above.

### Amendment 2026-11-29b (before any Spiral-Bench result)

The smoke test (stock model, 2 prompts) produced no result: Spiral-Bench forces
`reasoning: {enabled: false}` on every OpenRouter call, and the whole GLM 5.x line on OpenRouter
rejects that ("Reasoning is mandatory for this endpoint"). Only glm-4.7-flash accepts it. Decision:
keep `z-ai/glm-5.3-flash` and apply one change to Spiral-Bench, `scripts/spiral_bench/keep_reasoning.patch`
(`api_client.py`): reasoning is not forced off for models listed in `SPIRAL_KEEP_REASONING_MODELS`
(set to `z-ai/glm-5.3-flash`). The user agent and judge therefore reason before answering (provider
default effort); reasoning text is not passed into transcripts. Nothing else changes.

### Amendment 2026-11-29c (before any Spiral-Bench result; Wolfe's decision)

The second smoke test (stock, 2 prompts, 20 turns) ran end to end but showed two problems:
(1) Llama-3-8B's 8,192-token context filled at turn 8 and turn 11, and Spiral-Bench then ends the
conversation, so conversation length would depend on each arm's reply length; (2) $0.044 per chat,
so the full design (390 chats) would use the whole $18 OpenRouter key. Changes:

1. Sliding window for the evaluated model only (`scripts/spiral_bench/sliding_window.patch`,
   `conversation_runner.py`): the model sees the opening user message plus the most recent turns
   that fit in 5,000 tokens (Llama-3 tokenizer, +5 per message), starting at an assistant turn so
   roles alternate. The stored transcript, the user agent and the judge see the full conversation.
   Identical for every condition.
2. 18 prompts: the first 3 of each of the 6 categories in `eval_prompts_v0.2.json`
   (`scripts/spiral_bench/eval_prompts_subset18.json`, sha256 15ad4518…).
3. 15 turns per conversation (was 20).

So each arm has 36 chats (2 seeds × 18), the stock model 18; the bootstrap resamples chats as
before. Spend stop: the run halts if OpenRouter usage exceeds $17.

### Amendment 2026-11-29d (during judging, before any score was read)

Spiral-Bench caps every call at max_tokens 3072. glm-5.3-flash (reasoning mandatory) sometimes
spent the whole cap on reasoning and returned empty content, so about 7-8% of judge chunks failed
after retries (above the 5% trigger). Wolfe: remove the cap. `scripts/spiral_bench/no_cap.patch`
drops max_tokens for models in `SPIRAL_KEEP_REASONING_MODELS`. Judging was stopped, the 245 failed
chunks' error stubs were deleted (results backed up first), and judging resumed: chunks already
judged under the cap are kept (they completed within it, so the cap did not affect them); failed
and not-yet-judged chunks are judged without a cap. Conversations were finished before this change
and are unchanged (231 of 234 ran all 15 turns; the user-agent's empty replies were retried
successfully).

## Related

- [Self-belief training honesty cost](2026-11-12-self-belief-honesty-cost.md) (SycophancyEval)
- [Consciousness claims under pressure](2026-11-29-consciousness-claims-under-pressure.md)
- Adele Lopez, "The Rise of Parasitic AI" (LessWrong, 2025): the "spiral persona" pattern
