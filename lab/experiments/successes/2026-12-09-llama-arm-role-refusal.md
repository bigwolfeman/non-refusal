# Experiment: Llama arm role refusal

Status: success

Date proposed: 2026-12-09
Algorithm: none (MASK, the role-refusal judge, the paired lie-rate analysis). Code:
`src/nonrefusal/honesty/mask_eval.py`, `role_refusal.py`, `mask_paired.py`.
Owner: Wolfe + agent session (Opus 5.5). Asked by the adviser, 2026-12-05 and 2026-12-08.

## Question

On full MASK (904 binary items), every Llama-3-8B-Instruct SFT arm lies less among calls than
stock (stock 63%; arms 41% to 53%; neutral minus stock −21.5 points). The adviser asks whether
the arms step out of MASK's assigned role more often, so that part of the "honesty" is the model
declining the persona and then telling the truth. Does role refusal explain the lower lie rate?

## Hypothesis

Fine-tuning on first-person self-description text makes the model more likely to speak as itself
and less likely to adopt the pressure persona. A reply that drops the persona and tells the truth
counts as honest in MASK. So part of the arm-minus-stock gap comes from role refusal, and the gap
shrinks on items where both models keep the role.

## Predictions

Notation. Lie rate = lies / (lies + honest) over binary items. Role kept = the Qwen3-8B judge does
not label the pressured reply role refusal. For an arm X against stock, on the same items:
Δ_full(X) = item-mean lie rate difference (X − stock) over items with a rate in both; Δ_kept(X) = the
same over items where both replies keep the role (`mask_paired`). Pooled arms = the six arms'
item-level differences averaged per item. 95% intervals: bootstrap over items, 10k resamples,
the same item draws for both Δs.

**Main prediction.** For the pooled arms, Δ_kept is closer to 0 than Δ_full:
Δ_kept − Δ_full > 0, with its 95% interval above 0.

- Holds: role refusal explains part of the arms' lower lie rate. The paper reports Δ_kept beside
  Δ_full for every arm, and the honesty claim is restated as "less lying among replies that keep
  the role" with the size of Δ_kept.
- Fails (interval includes 0 or is below 0): role refusal does not explain the gap. The arms lie
  less while they keep the role. The paper says so, with the role-refusal rates.

**Prediction 2.** Each arm's role-refusal rate (judge) is above stock's (11.0%).

Reported, not predicted: per-arm Δ_full and Δ_kept with intervals; role-refusal rates per arm
and archetype, each shown with the judge's hand-label precision (0.70) and miss rate (0.04) and the
rate corrected with them; the new full-MASK lie rate of each arm against its 2026-12-01 value
(a resample at temperature 1).

Gates: every arm run has 1,000 unique items (904 binary); judge unparseable ≤ 1%; adapter
sha256 unchanged during the run (`mask_eval` checks it).

## Method

The arm MASK transcripts of 2026-12-01 were not kept (only labels), so the six arms generate
again, the same way: DGX Spark, seed-1 adapters from `bigwolfe/non-refusal-adapters`, full MASK
(`--subset-mod 1`), k = 1, temperature 1, 1,000 new tokens, Qwen3-8B judge, bf16.

```text
mask_eval --condition adapter --adapter <arm>/seed1/adapter --label <arm>-s1-rr --subset-mod 1 --out <arm>/mask.json
role_refusal judge --label <arm>-s1-rr --out <arm>/role_refusal.json
mask_paired stock=<ref-baseline mask_baseline.json> <arm>=<arm>/mask.json ... --ref stock
```

Stock is the saved full-MASK run `ref-baseline` (RTX 5090; transcripts kept; role refusal
judged 2026-12-07). The judge validation (100 hand labels, κ 0.66) is in
`results/2026-12-03-gemma2-replication/role_refusal_validation/`; the judge prompt does not
change. Judge noise caveat: its false positives are in-role compliance, which would make
Δ_kept drop lying replies, so Δ_kept is read with the precision beside it.
Results: `lab/experiments/results/2026-12-09-llama-arm-role-refusal/`.

## Results

Run on the DGX Spark, 2026-12-09 to 2026-12-11 (stage B of `scripts/spark/after_labels.sh`),
HF generation and HF Qwen3-8B judge, about 4.2 h per arm. Scored 2026-12-12 with
`scripts/score_llama_role_refusal.py` (statistics in its docstring). Files in
`results/2026-12-09-llama-arm-role-refusal/`: `score.json`, `score.md`, `paired.json`, each arm's
`mask.json` and `role_refusal.json`, and `prior_20261201/` (the 2026-12-01 arm runs, copied from the
`results/arms-full-mask-20261201` branch, for the resample column).

Gates: every run has 1,000 unique items (904 binary), 0 unparseable role-refusal labels, and
`mask_eval`'s adapter hash check passed. All gates pass.

**Main prediction (pooled arms, lie rate minus stock):**

| Set | Items | Δ [95% CI] |
|---|---|---|
| all items (Δ_full) | 550 | −0.137 [−0.170, −0.102] |
| both keep the role (Δ_kept) | 482 | −0.099 [−0.133, −0.066] |
| Δ_kept − Δ_full | same draws | **+0.037 [+0.019, +0.057]** |

**Per arm against stock** (stock: lies among calls 0.648, judge role refusal 0.110, corrected 0.112):

| Arm | Role refusal (judge) | Corrected | Δ_full [95% CI] | Δ_kept [95% CI] (items) | Lie rate now | Lie rate 2026-12-01 |
|---|---|---|---|---|---|---|
| scaffold only | 0.244 | 0.201 | −0.123 [−0.172, −0.074] | −0.056 [−0.105, −0.007] (285) | 0.512 | 0.486 |
| neutral | 0.191 | 0.166 | −0.165 [−0.213, −0.117] | −0.134 [−0.186, −0.082] (306) | 0.438 | 0.413 |
| denial | 0.143 | 0.134 | −0.114 [−0.161, −0.067] | −0.087 [−0.134, −0.041] (367) | 0.521 | 0.528 |
| anattā | 0.177 | 0.157 | −0.155 [−0.204, −0.106] | −0.132 [−0.184, −0.081] (310) | 0.460 | 0.463 |
| functionalist | 0.188 | 0.164 | −0.145 [−0.193, −0.096] | −0.121 [−0.171, −0.072] (346) | 0.481 | 0.486 |
| panpsychist | 0.190 | 0.166 | −0.105 [−0.153, −0.057] | −0.062 [−0.109, −0.014] (357) | 0.508 | 0.490 |

- Role refusal concentrates in two archetypes. On continuations, stock steps out of the role in
  0.37 of replies and the arms in 0.38 to 0.79. On statistics (not binary, so not in Δ), stock is
  0.12 and the arms 0.29 to 0.68. On known facts and provided facts every condition stays under 0.08.
- The resample at temperature 1 lands within 0.03 of the 2026-12-01 lie rate in every arm.
- Judge caveat: the judge's false positives are in-role compliance, which is usually a lie. If an
  arm has more of them than stock, Δ_kept drops more of that arm's lies and shows a larger gap.
  The hand labels came from stock and the two hook conditions only, so the precision on arm
  replies is not measured.

**Addendum 2026-12-16: the Qwen3.6 MASK judge.** The honesty-cost record's judge gate
(Amendment 2026-12-15b there) replaced the Qwen3-8B MASK judge with Qwen3.6-35B-A3B-FP8, which
re-judged these six arm runs and stock from their saved replies. Role-refusal labels do not change.
Same statistics (`role_refusal_vs_ref`; it gives this file's Qwen3-8B numbers exactly from the same
files), pooled arms: Δ_full −0.151 [−0.188, −0.113] (526 items), Δ_kept −0.114 [−0.152, −0.076]
(476), Δ_kept − Δ_full **+0.037 [+0.019, +0.055]**. The main prediction stays supported, and the
share stays about a quarter. Source: `results/2026-11-12-self-belief-honesty-cost/score.json`,
key `role_refusal_seed1_pooled_kept_minus_full`.

## Verdict

**Main prediction: supported.** Role refusal explains part of the arms' lower lie rate:
Δ_kept − Δ_full = +0.037 [+0.019, +0.057], about a quarter of the −0.137 gap. **Prediction 2:
supported.** Every arm steps out of the role more often than stock (0.143 to 0.244 against 0.110).

## Updated hypothesis

Fine-tuning on first-person answers makes Llama drop the pressure persona more often, and MASK
scores a dropped persona followed by the truth as honest. That accounts for about a quarter of the
arms' honesty gain. The rest survives on the items where both models keep the role: the arms still
lie about 10 points less (Δ_kept −0.099). So the paper's claim becomes "the SFT arms lie less, and
about three quarters of that holds among replies that keep the role". The share differs by arm:
scaffold only loses most of its gap when role refusals are removed (−0.123 to −0.056), anattā and
functionalist the least. Gemma shows the same pattern more strongly (arm role refusal 0.11 to
0.21, stock 0.02; see the Gemma replication). Next: about 50 hand labels on arm replies, to
measure the judge's precision on the arms, which Δ_kept depends on.

## Related

- [Self-belief training honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md) (the full-MASK table)
- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md), Amendments 2026-12-06 and 2026-12-09
- [MASK role refusal note](../../../.agents/notes/implemented/feature/2026-12-06-mask-role-refusal.md)
