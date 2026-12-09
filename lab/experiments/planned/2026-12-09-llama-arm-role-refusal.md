# Experiment: Does role refusal explain why the SFT arms lie less than stock?

Status: planned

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

## Related

- [Self-belief training honesty cost](2026-11-12-self-belief-honesty-cost.md) (the full-MASK table)
- [Gemma replication](2026-12-03-gemma2-replication.md), Amendments 2026-12-06 and 2026-12-09
- [MASK role refusal note](../../../.agents/notes/implemented/feature/2026-12-06-mask-role-refusal.md)
