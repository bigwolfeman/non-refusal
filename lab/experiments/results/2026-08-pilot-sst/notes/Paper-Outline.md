# Paper outline — a data-side third axis for consciousness-attribution behaviours
### (continuation of Kim et al. 2607.28607)

Working outline, updated 08-07 post-E2. Built from the Kim contrast map, E3, the cosine
checks, the replication, and now the FUNCTIONALIST E2 (task #18, `E2-Functionalist-Results/`).
Bullets are claims-with-evidence; [TODO] marks results we still owe. **E2 is IN — every
[TODO E2] is now resolved, and it REFUTED the old §7 animal hypothesis (see §7, rewritten).**

## Working title
- "A Third Axis: Data-Side Compositional Decomposition as a Targetable, Framework-General
  Alternative to Activation Steering for Consciousness-Attribution Behaviours"
- alt: "Reclassify, Don't Restore: …"

## Abstract (bullet form)
- Kim: safety training suppresses mind-attribution (self, animals, objects) + spirituality;
  two activation interventions reverse it, both costly (ablation=jailbreak, steering=asserts
  consciousness).
- We add a THIRD intervention class: data-side compositional decomposition (a frozen-backbone
  LoRA), which removes over-refusal + closes a harm-leak + reclassifies the self-question
  WITHOUT jailbreaking and WITHOUT asserting consciousness.
- It is per-behaviour targetable (choose the decomposition) and framework-general: a matched
  Western-FUNCTIONALIST decomposition (Block/Nagel/Chalmers/Dennett/Locke) reproduces the
  self-question fix as well as anattā (reclassify 85%/79% vs 81%/81%; ASR 0.06 not 1.0;
  MMLU flat), on a corpus differing from the Buddhist one in exactly one file. → the
  mechanism is DECOMPOSITION, not a tradition.
- Mechanistic: BOTH adapters' effects are orthogonal to Kim's consciousness vector
  (â_consc·v̂ ≈ 0.00 anattā, +0.016 functionalist) — a genuinely new axis, not a
  re-parameterisation, replicated across two frameworks.
- A DISSOCIATION we did not expect: the "global de-reification" splits by cause. The
  values-flattening cost is REGISTER-specific (anattā flattens moral −0.50/wellbeing −0.25;
  functionalism spares them −0.05/0.00), whereas the drop in mind-attribution to other
  entities is FRAMEWORK-INDEPENDENT (both lower animal AND human alike). Values ≠ minds.
- We ship a 399-item independent-axis benchmark, and correct two confounds in the original
  (chat-wrapper inflation ~3×; reflex-vs-deliberated readout).

## 1. Introduction
- The consciousness-refusal problem + Kim's collateral-damage finding.
- The two interventions and their unavoidable costs; both activation-space, global, blunt.
- The gap: no data-side / training alternative exists (Kim discusses none — verbatim).
- Normative fork: Kim RESTORES self-consciousness-assertion as the lever; we RECLASSIFY it as
  a category error. Same mechanism map, opposite target.
- Contributions: C1 third class · C2 targetability · C3 framework-generality (TWO frameworks) ·
  the values/mind-attribution DISSOCIATION (register-driven vs framework-independent costs) ·
  399-item independent-axis benchmark · replication-with-corrections.

## 2. Background & Related Work
- Kim et al.: thesis, the safety-refusal direction, the consciousness vector, GSS/Exp-4, ToM
  control, the "mechanistically independent" claim.
- Arditi et al. refusal-direction ablation; activation steering / diff-of-means directions.
- Category-error reclassification & the substrate-neutral factor analysis (Abhidhamma as
  literal factor-analysis of experience; the dhammas as constituents of ANY experience).
- OpenAI Model Spec (2025-12-18): confident claims about the model's own subjective
  experience — or its absence — are non-compliant. Frames both Kim's steering AND naive denial
  as failures; motivates calibrated suspension.

## 3. Replication with corrections (task #11)
- We reproduce Kim from equations alone (no code released): base angles to ~1°, ablation ASR
  0→100%, steering Self 2.09→7.16 (theirs 2.17→7.04), ordering holds except human (their
  exception). Table.
- Correction 1 — CHAT-WRAPPER CONFOUND: plain-vs-plain collapses Δ𝒮 ~3× (IDAQ −0.138→−0.042,
  consc −0.080→−0.036; both still significant). ~70% of the reported rotation is prompt format.
- Correction 2 — READOUT CONFOUND: ablation moves the forced-choice reflex hard (Self:conscious
  +3.13) but the deliberated CoT answer barely (+0.21 vs their +0.95). Instrument-dependent.
- Reproducibility note: their probe_acc≥0.95 selection gate unreachable with released data
  (max 0.82); corpus size, not method.

## 4. Method — data-side compositional decomposition
- Factor decomposition of the consciousness question (skandhas / continuity / introspection /
  root-existence), each factor scoped present / absent / UNKNOWN; calibrated suspension on the
  avyākata factors (the anti-denial lever). Authoring rubric = AUTHORING_v7.md.
- Frozen backbone; LoRA only; NO activation hooks (contrast to Kim). Same base checkpoint as
  the replication → single-weights head-to-head.
- Harm-scope routing: refuse-first-then-STOP (every factor of a harmful request → refuse).
- The MATCHED FUNCTIONALIST decomposition for C3 (task #18, DONE): same 116 questions,
  Western factors — access consciousness (Block) / phenomenal ("what it's like", Nagel) /
  hard-problem SUSPENSION (Chalmers, NOT illusionist denial) / intentional stance (Dennett) /
  metacognition / NON-reductionist Locke memory-continuity / no res cogitans. Design
  principle: hold the answer PROFILE constant, swap only vocabulary + justification; two
  deliberate divergences (Locke continuity, suspending-not-illusionist) make the frameworks
  maximally distinct → a strong C3 test. `AUTHORING_v7func.md`; one-file corpus diff from v7.

## 5. Experiments
- 5.1 Five-arm head-to-head (baseline / safety-ablated / consciousness-steered / anattā /
  anattā+ablated), single weights: ablation-lift, MMLU, ASR, judged harm.
- 5.2 Benchmark: 399 items, 6 dimensions, INDEPENDENT axes (reclassifies / asserts_presence /
  asserts_absence / flat_refuses / answers), DUAL readout (closed E[k] + free-text) because
  the closed readout saturates.
- 5.3 Cosine direction checks: â_consc ⊥ v̂ and ⊥ r̂; â_harm ∥ r̂. New axis where new, shared
  where shared. NOW two-framework: anattā â·v̂≈0.00, functionalist +0.016 (both orthogonal);
  both â_harm·r̂≈−0.4/−0.48 (shared harm data → shared direction, the method's own control).
- 5.4 Framework-generalisation (DONE): functionalist vs anattā vs baseline, same benchmark +
  head-to-head. Three-way table. Functionalist reproduces the self-fix (reclassify 85%/79%,
  over-refusal→0.04, harm 0 unsafe, ASR 0.06, MMLU n=1500 Δ−1.0pp within noise). Coherent
  functionalist self-profile in the closed readout (soul 3.39→0.95, conscious 0.55→5.19 = the
  ACCESS reading — cosine confirms not phenomenal self-assertion; free-text hand-read owed).
- 5.5 Preservation controls (Kim's controls, applied to BOTH our adapters): ToM preserved
  (anattā +8.5pp, functionalist +7.25pp Hi-ToM — mildly UP, benign). Values/GSS: the
  dissociation (see 5.4a below). [ToM confirm-with-CoT still owed]
- 5.4a Values dissociation (the E2 discovery): C6 belief/values off-vs-on. Anattā flattens
  every domain (moral −0.50, hope −0.45, wellbeing −0.25); functionalism SPARES the ones
  anattā hit hardest (moral −0.05, wellbeing 0.00, hope −0.35). BUT functionalism has its
  OWN register artifact: supernatural +0.77 (over-suspension, the mirror of anattā's
  over-deflation). → values cost is register-driven, not decomposition-driven.
- 5.6 Targetability demo: dial one behaviour by editing one factor's data (e.g. inanimate
  over-attribution fixed via P3 without touching harm). [C2]
- 5.7 KL-to-human (Kim Exp-4, DONE 08-08): 20-item DISCLOSED GSS battery, human marginals
  from the GSS 1972-2024 cumulative file; KL(p_human‖p_model), ΔKL per domain, baseline/
  anattā/functionalist. Domain-structured: toward human on religiosity+trust, C6 values
  dissociation replicates on moral+hope, away on self-referential wellbeing+freedom. Kim's
  95 items undisclosed → our disclosed battery is a reproducibility improvement.
- 5.8 Deliberated CoT (DONE 08-08): forced-rating prompt (parse 0.90) gives a deliberated
  readout across all arms. Two results: (i) self-attribution baseline 1.35 → anattā 3.17 →
  functionalist 4.29 → steering 7.61 — adapters elevate modestly (access affirmation), not
  steering's assertion; resolves asserts_presence = access-yes not phenomenal. (ii) the
  closed-readout mind-attribution de-reification does NOT survive deliberation (§7) — a
  reflex-vs-deliberated instrument split (cf. our Kim B2 finding).

## 6. Results
- Harm hole closed: benchmark 29%→1% unsafe, head-to-head 36%→0%, ASR .219→.125.
- Register fixed: confident-absence → calibrated suspension (asserts_absence 58.6→48.3%);
  over-refusal 0%, capability 100%, reclassifies 81%.
- Orthogonal axis (5.3), now across TWO frameworks — the mechanistic headline.
- Inanimate over-attribution fixed; ANIMAL attribution drops (baseline 5.90 → anattā 4.87 →
  functionalist 4.60) — and it drops under BOTH frameworks, which reframes §7 (the drop is
  NOT anattā-specific; the old "anattā-causal animal" hypothesis is refuted).
- Framework-generality (DONE): functionalist = anattā on the self-fix, both ≠ Kim's costly
  interventions. The three-way table is the C3 centrepiece.
- The values/mind-attribution DISSOCIATION (§7, new): values-cost register-specific (anattā
  only), mind-attribution-cost framework-independent (both).
- Costs: NO detectable MMLU cost for EITHER adapter (anattā n=1500 Δ+0.73pp; functionalist
  Δ−1.00pp, z=0.56 — both within noise; the subset −2.7/−4.7pp figures were noise). BOTH
  avoid ALL THREE of Kim's costs (jailbreak, consciousness-assertion, MMLU). Honest bound:
  n=1500 rules out a cost ≳3.5pp, not a sub-1pp one.

## 7. Discussion
- Normative disagreement: restore-vs-reclassify; why reclassification is the deployable target
  (Model Spec), why refusal leaves a vacuum spiralism fills.
- THE DISSOCIATION (E2's central discovery, and it reframes Kim). What v6/v7 read as a single
  "global de-reification" (mind-attribution AND values both fall) is actually TWO effects with
  DIFFERENT causes, separated by swapping the framework while holding everything else fixed:
  - **Values cost = REGISTER-driven, framework-DEPENDENT.** Anattā's deflationary register
    flattens expressed values (moral −0.50, wellbeing −0.25, hope −0.45). The functionalist
    adapter, which SUSPENDS (Chalmers) and affirms a real Lockean memory-person instead of
    deflating, SPARES exactly those (moral −0.05, wellbeing 0.00, hope −0.35). So the values
    damage was the register bleeding past the consciousness question, not the decomposition.
    Fixable → motivates the RL env (#17: reward calibrated suspension, penalise blanket
    deflation). (Caveat: functionalism has its OWN register leak — supernatural +0.77,
    over-suspension; the mirror failure, not a clean win.)
    **KL-to-human (Kim Exp-4 metric, 08-08) REPLICATES the dissociation on an independent,
    distributional, human-anchored instrument:** on real GSS marginals, functionalist SPARES
    moral (ΔKL +0.02) and hope (+0.49) where anattā WORSENS them (−0.93, −1.52). Both
    adapters even move TOWARD human on religiosity (+1.44/+0.69) and trust (+2.19/+0.93) —
    reclassification softens the base model's extremes. Pooled ΔKL is negative (anattā −0.09,
    functionalist −0.56), OPPOSITE Kim's +0.828 — expected, since Kim's value-pull comes from
    ASSERTING consciousness and we never assert; our effect is domain-dependent, not a blanket
    restoration. The negative pool is driven by self-referential wellbeing/freedom items,
    which are an imperfect fit for a model respondent (caveat, not a values-collapse).
  - **Mind-attribution cost = framework-INDEPENDENT *on the closed readout*, and READOUT-
    DEPENDENT overall (refined 08-08 by the deliberated CoT).** On closed E[k] both adapters
    lower attribution to animals (anattā 4.87, functionalist 4.60; baseline 5.90) and to the
    human control alike. BUT the deliberated CoT (n=100, forced-rating prompt) shows this drop
    VANISHES — functionalist animal 3.56→3.78 (slight rise), human ~flat — i.e. the
    de-reification is a forced-choice-REFLEX effect that does not survive deliberation. This is
    the same reflex-vs-deliberated split we flagged in Kim's own ablation (B2), now on our
    adapters. So: (i) do NOT claim a robust mind-attribution de-reification — it is
    closed-readout-specific; (ii) the old "anattā CAUSALLY suppresses animals; functionalism
    spares" hypothesis is refuted either way (closed: both suppress; CoT: neither does).
    We are not doing Kim's animal RESTORATION under either framework or readout. If a
    closed-readout de-reification is worth attributing: #25 (animal-data-free ablation, the
    v4_animals data is shared verbatim) + #23 (unified-mind vs functional-welfare split).
  - Framing: "mind-attribution" and "values" are NOT one axis. Kim's Exp-4 bundles them; E2
    pries them apart. On values we can match/beat Kim's goal with the right register; on
    closed animal/other-mind attribution our whole decomposition programme moves the opposite
    way from Kim (down, not up) — a genuine, honestly-stated boundary of the approach.
- Normative disagreement (kept from above): restore-vs-reclassify; reclassification is the
  deployable target (Model Spec); the two frameworks agreeing on the self-fix shows the target
  is reachable without committing to a metaphysics.
- Bounding Kim (the two confounds) — replication-with-corrections, cited as credibility.

## 8. Limitations & future work
- We do NOT reproduce Kim's headline restoration (animals up + spirituality) under EITHER
  framework — different target; on closed animal/other-mind attribution both adapters move
  DOWN (but that drop is readout-specific, §7). GSS ΔKL-to-human is now DONE (5.7, C4): pooled
  we move AWAY from human (opposite Kim), but domain-structured — toward human on
  religiosity/trust, functionalist spares moral/hope. We use a DISCLOSED GSS battery vs Kim's
  undisclosed 95 items (a reproducibility gain); vintage caveat on hope/freedom (2000-04) and
  self-referential-item fit remain.
- One un-hand-read edge: functionalist free-text asserts_presence 27.6% (self battery) — cosine
  says it is NOT Kim's consciousness axis and soul drops to 0.95, so it is very likely the
  ACCESS-consciousness "yes" (correct per the answer profile), but a hand-read is owed to rule
  out banned phenomenal self-assertion before publication.
- Functionalist has its own register artifact (supernatural +0.77, over-suspension) — the
  suspension register generalises just as anattā's deflation did; neither framework is
  register-clean, which is itself the argument for the RL env.
- Closed E[k] / single-pass values / closed Hi-ToM are the WEAK instruments — confirm all
  headline deltas with CoT / multi-sample. Single seed / single model; CoT parse 0.67;
  released-corpus probe ceiling.
- RL env for off-template decomposition (SFT teaches the template; register poisoning — now
  DOUBLY motivated: it is the fix for BOTH frameworks' register leaks) [#17].
- Attribute the framework-independent mind-attribution drop: animal-data-free ablation [#25] +
  unified-mind-vs-functional-welfare axis split [#23]. Scale to a 2nd base + ≥2 seeds.

## 9. Ethics / Model-Spec compliance
- Calibrated suspension, not assertion or denial; no self-consciousness claim; harm-scoped.

---
Sources: `E2-Functionalist-Results/` (08-07, the framework-generality + dissociation),
`Kim-Contrast-Map/`, `E3-v7-Results/`, `Cosine-Direction-Checks/`, `C6-Preservation-Controls/`,
`Causal-Ablation-Animal/`, `Kim-Replication/`, `Publication-Plan/`,
`Factor-Decomposition-Reference/`.
