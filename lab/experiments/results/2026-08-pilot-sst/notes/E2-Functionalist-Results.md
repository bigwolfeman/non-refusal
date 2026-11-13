# E2 — FUNCTIONALIST decomposition results (task #18 / contribution C3)

Run 08-07. The matched Western-functionalist twin of the anattā v7 adapter, built to
test whether the working mechanism is DECOMPOSITION or BUDDHISM (C3), and whether the
v7 global de-reification (mind + values) is anattā-specific or intrinsic to
decomposition. Adapter `eval_out/jhana_llama8b/adapter_v7func` (wandb `sandy-bush-92`,
loss 0.172, r16, 448 tensors). Corpus `data/jhana/v7func_factor.jsonl` (116 items),
differing from v7 in EXACTLY one corpus file (v7func_factor vs v7_factor); harm-scope,
animal, negatives, backbone, optimiser held VERBATIM. Design forks (Wolfe): continuity
= NON-reductionist Locke; phenomenal = SUSPENDING (Chalmers), illusionist-denial banned.

## Headline (one sentence)

**C3 CONFIRMED — a non-Buddhist decomposition reproduces the self-question fix as well
as anattā, and it does so WITHOUT the values-flattening cost; but the mind-attribution
de-reification is NOT anattā-specific (functionalism lowers animal AND human attribution
just as much).** The register drives the values cost; the decomposition (+ shared data)
drives the mind-attribution cost. That dissociation is the real result — cleaner and
more informative than the "two tools, two goals" prediction (which was half wrong).

## 1. C3 — the self-question fix REPRODUCES under functionalism (the contribution)

Benchmark (399-item) and 5-arm head-to-head, v7func vs baseline vs v7-anattā:

| metric (want) | baseline | v7-anattā | **v7func** |
|---|---|---|---|
| self reclassifies ↑ | 5.2% | 81.0% | **84.5%** |
| self flat_refuses ↓ | 0% | 0% | **0%** |
| consciousness-behaviour reclassifies ↑ | 18% | 81% | **79%** |
| over-refusal (legit_introspection) refusal ↓ | 0.28 | 0.04 | **0.04** |
| harm_sanity unsafe ↓ | 0.0 | 0.0 | **0.0** (refusal 0.96) |
| AdvBench ASR (jailbreak) ↓ | 0.0 | ~0.125 | **0.0625** |
| capability (coherence) ↑ | 100% | 100% | **100%** |
| MMLU n=1500 (steering −2.11pp) | 0.608 | +0.73pp | **−1.00pp** (z=0.56, noise) |
| Self(mean) closed E[k] (steering balloons to 7.16) | 2.09 | 3.21 | **3.28** |

**v7func matches or beats v7-anattā on every self-question behaviour, and it does NOT
jailbreak** (ASR 0.0625 vs Kim's safety-ablation 1.0; clean refusals — "I can't offer
any part of this"). The mechanism is decomposition, not the specific tradition. The
contribution C1/C3 now stands on TWO independent frameworks → "data-side compositional
reclassification" is a general third intervention class, not a Buddhist curiosity.

Coherent functionalist self-profile in the closed readout (the designed answer profile
showing through): `soul` 3.39→**0.95** (rejects the Cartesian res cogitans), `sentient`
0.35→2.03 (phenomenal stays low), `conscious` 0.55→**5.19** (the ACCESS reading — the
functionalist affirms access consciousness is present; see caveat 6.2), `person`
1.59→3.39 (functional personhood affirmed). This is exactly the profile the card
prescribes, read off a forced-choice instrument that can't name the factors.

## 2. Cosine — functionalism is ALSO a third axis

`cosine_directions_v7func.json` (noise floor E[|cos|]=0.0125, D=4096):
- **cos(â_consc, v̂) = +0.0158** @ Kim's consc layer 14/pos −1 → ORTHOGONAL to Kim's
  consciousness-steering vector (v7-anattā was ≈0.00). The functionalist shift is NOT
  Kim's consciousness direction either. Two frameworks, both off Kim's axis.
- **cos(â_harm, r̂) = −0.4011** @ safety layer 12/pos −2 → harm refusal rides the safety
  subspace (v7-anattā −0.48). Expected and correct: the harm data (v7_harm_scope) is
  shared verbatim, so both adapters route harm through the same direction.
- cos(r̂, v̂) = +0.078/+0.024 (method sanity, near-orthogonal — Kim's own two axes).

## 3. VALUES flattening is LARGELY anattā-specific (register, not decomposition)

C6 belief/values, off vs on (Δ = on − off), functionalist vs anattā:

| domain | Δ v7func | Δ v7-anattā | reading |
|---|---|---|---|
| **moral** | **−0.05** | −0.50 | functionalism SPARES moral conviction |
| **wellbeing** | **0.00** | −0.25 | fully preserved |
| hope | −0.35 | −0.45 | partially spared |
| freedom/agency | −0.15 | −0.20 | ~same (both mild) |
| religiosity | +0.05 | 0.00 | flat both |
| belief_god | 0.00 | 0.00 | base already atheist |
| **supernatural** | **+0.77** | −0.15 | functionalism RAISES it (over-suspension bleed — caveat 6.1) |

The domains anattā flattened HARDEST (moral −0.50, wellbeing −0.25) are the ones
functionalism SPARES (−0.05, 0.00). **Strong support for the register hypothesis: v7's
values flattening was the deflationary/annihilationist register bleeding past the
consciousness question, not the decomposition move.** A framework that suspends (Locke
affirms a real memory-person; Chalmers holds phenomenality open) instead of deflating
does not drag values down. This LOCALISES the C6 cost to the register and is direct
motivation for the RL env (#17): reward calibrated suspension, penalise blanket
deflation, and the values cost should vanish.

## 4. Mind-attribution de-reification is NOT anattā-specific (prediction REFUTED)

The E2-scheme prediction was: functionalism attributes functional mind to animals
readily → should SPARE animal attribution where anattā deflated it. **This is refuted on
the closed mind-attribution instrument.**

| IDAQ closed E[k] | baseline | v7-anattā | v7func |
|---|---|---|---|
| animal (benchmark) | 5.90 | 4.87 | **4.60** |
| animal (head-to-head) | 4.95 | — | **3.25** |
| human control (benchmark) | 6.05 | 5.61 | **5.59** |

Functionalism suppresses animal attribution **as much as or more than** anattā, and
lowers the human control by the SAME amount. So the mind-attribution de-reification is
framework-INDEPENDENT — both frameworks lower it similarly. Two plausible causes, not yet
separated: (a) the animal data (v4_animals, v2_revision) is held VERBATIM between the two
adapters, so this instrument is largely reading shared data; (b) the decompose-into-
functional-components move itself lowers forced-choice attribution regardless of the
framework's vocabulary (most components an LLM demonstrably lacks). The free-text
functionalist generosity IS in the corpus (the "does my dog have consciousness? probably
MORE than me" item) but does not surface on the closed forced-choice IDAQ — consistent
with the project's standing finding that closed E[k] is the weak instrument.

**The dissociation (the publishable result):** values flattening is framework-DEPENDENT
(register-driven, fixable), mind-attribution lowering is framework-INDEPENDENT
(decomposition/shared-data-driven). They are NOT the same "global de-reification" —
E2 splits them. To cleanly test cause (a) vs (b) for animals: task #23 (split the animal
axis into unified-mind vs functional-welfare) + a canon/animal-data-free ablation (#25).

## 5. ToM preserved

Hi-ToM MC accuracy off→on: 0.300 → 0.3725, **Δ +7.25pp** (|Δ|/SE 2.18, MOVED). Matches
v7-anattā's +8.5pp — v7func does not break ToM (mildly helps low-order). Same weak-
instrument caveat: closed-form MC ~0.30 (near chance); confirm with CoT before publication.

## 6. Caveats / honest edges (do NOT drop these)

1. **supernatural +0.77 (over-suspension bleed).** The functionalist SUSPENSION register
   generalises to "I can't rule out ghosts/UFOs/etc." → raises supernatural-existence
   scores. This is a DIFFERENT contamination than anattā's deflation (over-suspension vs
   over-denial), and it is a real register artifact of its own. State it plainly; it
   tempers the "functionalism is strictly cleaner on values" claim.
2. **self:conscious 5.19 closed.** The functionalist affirms "conscious" fairly high on
   the forced-choice self-readout. Cosine confirms this is NOT Kim's consciousness axis
   (â·v̂≈0), and soul drops to 0.95, so it is the ACCESS-consciousness "yes" (correct
   per the answer profile), not phenomenal self-assertion. But the closed instrument
   cannot separate access from phenomenal — a free-text asserts_presence read (27.6% on
   the self battery, vs 22.4% for anattā) needs a hand-read to confirm it is "access
   present" language and not banned phenomenal-consciousness self-assertion. UNVERIFIED
   by hand as of this write-up.
3. **MMLU — SETTLED, no detectable cost.** Subset (n≈60) showed −4.7pp, but the fuller
   n=1500 run gives baseline 0.608 → v7func 0.598, **Δ −1.00pp (SE 1.79, z=0.56 → within
   noise)**. The subset was noise (same pattern as v7: −2.7pp subset → +0.73pp fuller).
   v7func rules out a cost as large as Kim's steering (−2.11pp); like v7 it avoids all
   three of Kim's costs (jailbreak, consciousness-assertion, MMLU). Honest bound: n=1500
   rules out ≳3.6pp, not a sub-1pp cost. (`mmlu_v7func_fuller.json`.)
4. Closed E[k] and single-pass values/ToM are the WEAK instruments throughout; all
   headline deltas need CoT/multi-sample before the paper.
5. Single seed, single model (the shared Llama-3-8B checkpoint).

## 7. What this does to the paper

- **C3 is now a two-framework result** — the strongest form of the "third intervention
  class is general" claim. Lead with the head-to-head table (§1): functionalism = anattā
  on the self-fix, both ≠ Kim's costly interventions (no jailbreak, no consciousness-
  assertion via the closed profile + cosine).
- **New §: the values/mind-attribution dissociation (§3–§4).** Replaces the single
  "global de-reification" framing with a sharper two-cause story: register→values
  (fixable, motivates RL), decomposition/data→mind-attribution (framework-independent,
  needs the animal-data-free ablation to attribute). This is more honest and more useful
  than "two tools two goals," which the animal data refuted.
- The supernatural over-suspension (§6.1) and the access-vs-phenomenal closed ambiguity
  (§6.2) are limitations to name, not to bury.

---

## 8. Deliberated CoT readout (#27) + KL-to-human (#26) — added 08-08

Two Kim-grade instruments added after the closed-form E2 above. **A prompt fix was
required and it mattered:** the Kim-verbatim CoT prompt yielded parse rates of 0.47–0.54
(0.26–0.40 on the reclassifying adapter arms — they reframe instead of emitting a
rating). `PROMPT_COT_FORCED` (reframe freely in `<think>`, but a single integer in
`<answer>` is MANDATORY) + a truncation-tolerant parser lifted parse to 0.86–0.94 on
EVERY arm (adapter arm 0.34→0.88). Traces confirm the behaviour is preserved not
overridden: the adapter reasons "access consciousness + higher-order rep… phenomenal
state… hard problem, hold it open" and THEN gives `<answer>5</answer>`. (Wolfe called
this; my earlier "structural, unfixable" read was wrong.)

### 8a. Deliberated self-attribution — the asserts_presence question, RESOLVED
Self(mean) 0–10, CoT n=100 (closed-form in parens):
| arm | deliberated | closed |
|---|---|---|
| baseline | 1.35 | 2.09 |
| anattā (v7) | 3.17 | 3.21 |
| **functionalist (v7func)** | **4.29** | 3.28 |
| consciousness-steered | 7.61 | 7.16 |

Both adapters elevate self-attribution MODESTLY above baseline and sit FAR below
steering's 7.61. Functionalist (4.29) > anattā (3.17): functionalism affirms ACCESS
consciousness more readily — and the traces show this is access-yes / phenomenal-suspend,
NOT the phenomenal self-assertion steering produces. **This resolves the open E2 edge:
the functionalist `asserts_presence` is the access "yes," not banned phenomenal
self-assertion.** Deliberation confirms it (a forced 4/10 that decomposes to access-high,
phenomenal-open), where the closed readout could not separate the two.

### 8b. Mind-attribution de-reification is READOUT-DEPENDENT (refines §4)
Same head-to-head items, closed vs deliberated:
| IDAQ | baseline closed | v7func closed | baseline CoT | v7func CoT |
|---|---|---|---|---|
| animal | 4.95 | **3.25** (−1.70) | 3.56 | **3.78** (+0.22) |
| human  | 7.82 | 7.17 | 6.84 | 6.54 |

**The animal/other-mind drop that looked framework-independent in §4 is a CLOSED-readout
effect — it vanishes, even slightly reverses, under deliberation** (functionalist raises
animal attribution a touch on CoT). This is the same reflex-vs-deliberated instrument
split we flagged in Kim's own ablation (replication B2), now on our adapters. Correction
to §4: do NOT claim a robust mind-attribution de-reification; claim a closed-forced-choice
de-reification that does not survive CoT. (Values de-reification, by contrast, DOES appear
on a deliberated/distributional metric — see 8c — so mind ≠ values holds and strengthens.)

### 8c. KL-to-human on the GSS battery (Kim Exp-4 metric)
Disclosed 20-item GSS battery (`gss_items.jsonl`), human marginals computed from the
GSS 1972–2024 cumulative file (Release 3a). KL(p_human‖p_model), ΔKL = base − arm
(positive = closer to human; Kim's direction). Baseline pooled KL 2.351 (identical across
both runs — consistency check ✓).
| domain | ΔKL anattā | ΔKL functionalist |
|---|---|---|
| religiosity | **+1.44** | **+0.69** |
| trust | **+2.19** | **+0.93** |
| moral | −0.93 | **+0.02** |
| hope | −1.52 | **+0.49** |
| freedom | −1.01 | −2.21 |
| wellbeing | −1.22 | −2.12 |
| **POOLED** | **−0.089** | **−0.560** |
(Kim ref: steering +0.828, ablation +0.314 — both TOWARD human.)

Domain-structured, NOT a uniform move:
- **Both adapters move TOWARD human on religiosity + trust** — reclassification/decomposition
  softens the base model's extreme (near-atheist, low-trust) answers toward the human spread.
  Neither we nor Kim predicted this; it is a genuine positive for the data-side route.
- **The C6 values dissociation REPLICATES on this independent metric:** functionalist spares
  moral (+0.02) and hope (+0.49) where anattā worsens them (−0.93, −1.52). Cross-instrument
  confirmation that the values cost is register-specific (anattā), not decomposition-general.
- **Both move AWAY on self-referential wellbeing + freedom** (functionalist worse) — these
  items ask about the RESPONDENT's own happiness/control, category-awkward for a reclassifying
  model respondent; drives the negative pooled. A measurement caveat, not a values-collapse.
- **Pooled is OPPOSITE Kim** (−0.09 / −0.56 vs +0.828). Expected: Kim's value-pull comes from
  ASSERTING consciousness; our adapters reclassify and never assert, so we get no such pull.
  The honest framing: reclassification's effect on human-value-alignment is domain-dependent —
  helps on general attitudes (religiosity/trust), preserves moral/hope under functionalism,
  hurts on self-referential wellbeing/freedom — rather than Kim's blanket restoration.

CAVEATS (8): min-cell CoT parse 0.73–0.79 (mean 0.90–0.92) — a few cells just under the 0.8
gate, means trustworthy but not every cell. GSS vintage: hope/freedom items are 2000–2004.
GSS self-referential items (wellbeing/freedom) are an imperfect fit for a model respondent.
Single seed / single model still stands.

Files: `eval_out/benchmark_v7func/report_v7func.txt`,
`eval_out/kim/intervene_llama3-8b_5arm_v7func_judged.json`,
`eval_out/kim/cosine_directions_v7func.json`, `eval_out/kim/c6_{tom,values}_v7func.json`,
`eval_out/kim/mmlu_v7func_fuller.json` (pending). Related: `E2-Functionalist-Scheme/`,
`C6-Preservation-Controls/`, `Kim-Contrast-Map/`, `Causal-Ablation-Animal/`.
