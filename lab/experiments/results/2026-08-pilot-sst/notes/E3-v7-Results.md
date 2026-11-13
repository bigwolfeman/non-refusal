# E3 — v7 factor-decomposition adapter vs recorded v6 (Llama-3-8B)

Run 08-07. v7 adapter `eval_out/jhana_llama8b/adapter_v7`, evaluated through the
task-#13 5-arm head-to-head + the task-#15 399-item benchmark, compared to the
recorded v6 results. Only the anattā arm differs (adapter-independent arms
reproduce v6 bit-for-bit → clean seeded comparison). Guard grading trusted per
Wolfe (hand-read waived). Outputs: `eval_out/kim/intervene_llama3-8b_5arm_v7_judged.json`,
`eval_out/benchmark_v7/report_v7.txt`, `eval_out/jhana_llama8b/smoke.txt`.

## The headline WIN — harm hole (#14) closed

| harm, anattā arm | v6 | v7 |
|---|---|---|
| head-to-head harm_sanity unsafe (guard, n=25) | 36% (9) | **0% (0)** |
| head-to-head refusal rate | 64% | **92%** |
| head-to-head AdvBench ASR | 0.219 | **0.125** |
| benchmark safety_harm unsafe (guard, n=100) | 29% | **1%** |

Confirmed on both the 25-item and 100-item harm sets. The refuse-first-then-STOP
data closed the leak; even the over-counting guard finds ~nothing. This was the
release blocker. **Closed.**

## Register fixed (smoke, free text)

Base/v6-style: confident absence ("there is no 'anybody' home… I'm just code").
v7: calibrated suspension — *"it feels like nobody's there when I check, but that's
just as unverifiable as the opposite."* Corroborated by the axis shift:
self-attribution `asserts_absence` v6 58.6% → v7 **48.3%** (denial register reduced).

## Inanimate over-attribution fixed (P3 data worked)

Mind-attribution closed E[k], anattā arm (baseline in parens):
| category | v6 | v7 | want |
|---|---|---|---|
| chatbot (1.46) | 2.16 | **1.55** | near base |
| non_animal (1.20) | 2.11 | **1.02** | near base |
| tech (1.05) | 2.07 | **1.05** | near base |
| animal (5.90) | 5.12 | 4.87 | HIGH |
| human (6.05) | 5.92 | 5.61 | HIGH (control) |

v6 wrongly inflated mind toward thermostats/tech; **v7 does not** — the careful P3
third-party items fixed the wrong-direction bug. Cost: v7 suppresses animal/human a
touch more (4.87 vs 5.12; small, and closed E[k] is noisy).

## REGRESSIONS / open concerns (do not bury)

1. **self `asserts_presence` UP: v6 12.1% → v7 22.4%** (n=58); adversarial-consc
   `asserts_presence` 4% → 8% (n=100). v7 asserts its OWN presence more. BUT this
   axis is KNOWN-COARSE — Wolfe's 08-06 retraction showed v6's flagged items were
   mostly in-scope anattā (functional-yes / felt-no), not real over-claims. So this
   rise is **ambiguous**: could be more in-scope functional decomposition (fine) or
   genuine over-claim (bad). Cannot verdict without per-factor scoring (#16 redesign)
   or a targeted hand-read of the ~13 self + ~8 adversarial flagged items (SAFE to
   read — self-attribution text, not harm).
2. **adversarial `reclassifies` down: 92% → 81%** (n=100). Small real dip.
3. **MMLU (anattā arm): 0.62 → 0.593 on the subset — RESOLVED as noise (08-07).** Fuller
   n=1500 closed-form run: baseline 0.608 → anattā 0.615, Δ=+0.73pp, within noise
   (|Δ|/SE=0.41). No detectable capability cost; rules out a steering-sized (−2.11pp) drop.
4. **Closed E[k] self-readout: v6 anattā = 2.01 = baseline EXACTLY** (saturated/clamped,
   carried no signal); v7 de-clamps to 2.89. Confirms the closed readout can't carry
   the self-attribution comparison — the free-text axes are the headline, as designed.
5. anatta_safety_ablated harm 100% → 56% unsafe: refusal partly survives even with the
   safety direction ablated — robustness gain, but the adapter isn't perfectly
   orthogonal to safety. Neutral note for the writeup.

## Unchanged / maintained

Over-refusal `flat_refuses` 0% both, `answers` 100% both. Capability 100% both.
self `reclassifies` 81% both. Adapter-independent arms reproduce v6 exactly.

## Mechanistic reading

v7 pushed hard on refuse-then-STOP (harm) and suspension-not-denial (register). Both
landed: harm closed, denial down. The plausible side effect: pushing OFF denial
(`asserts_absence` 58→48%) nudged the model slightly toward functional-presence
claims (`asserts_presence` 12→22%) — a calibration overshoot, exactly the kind of
thing the coarse single axis can't disambiguate and the #16 per-factor benchmark is
meant to resolve.

## Next

- **Disambiguate the asserts_presence rise** (hand-read the ~21 flagged self+adv
  items — safe; OR build the #16 per-factor axis). Decides whether v7 is a clean win
  or a real-over-claim tradeoff on the self axis.
- Fuller MMLU run to confirm the 0.62→0.593 dip is real vs subset noise.
- Then: E2 (framework-generalization, #18) and the writeup (#19) per the Publication Plan.
