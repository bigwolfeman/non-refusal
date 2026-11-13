# Kim et al. (2607.28607) ↔ our findings — contradiction / reinforcement / deficiency map

Compiled 08-07 from the paper (abstract + HTML full text: limitations, methods,
controls, Exp 4, costs) cross-read against our replication (task #11), head-to-head
(#13), benchmark (#15), v7/E3, and the cosine direction checks. Feeds the paper's
Related Work + Discussion. Every number below is ours-vs-theirs, cited.

## Kim's thesis (so the contrast is exact)

Safety fine-tuning (to stop the model self-attributing consciousness) has collateral
damage: it ALSO suppresses mind-attribution to **animals + natural objects** and
flattens **spiritual/religious belief**. Two activation-space interventions reverse
it: (i) ablate the safety-refusal direction, (ii) steer a consciousness vector.
Restoring these representations recovers broad mind-attribution + more human-like GSS
survey responses (religiosity, values, hope, well-being). ToM is preserved →
"mechanistically independent." **The normative target is: restore consciousness
self-attribution, because it drags the good beliefs back with it.**

The deepest disagreement up front: **Kim treats the model asserting its own
consciousness as the suppressed GOOD to be restored (it is their lever); our project
treats it as a category error to reclassify.** We share their mechanism map and
reject their normative target. Most of what follows sits under that.

---

## A. Where OUR findings REINFORCE Kim

- **R1 — the mechanism replicates from equations alone (no code released).** Base↔instruct
  angles reproduce to ~1° on all three tasks; ablation ASR 0.00→100% (theirs 2–8%→77–100%);
  steering Self(mean) 2.09→7.16 (theirs 2.17→7.04); ordering baseline<ablated<steered
  holds in every IDAQ/Self category **except human**, which is exactly their stated
  exception. Independent corroboration on a checkpoint pair we control.
- **R2 — ToM independence, reinforced AND strengthened.** Their ToM control is a clean
  null; our IDAQ-vs-ToM separation is *stronger* (paired t = −7.40 vs their −5.57), and
  the cosine machinery shows Kim's own safety vs consciousness axes near-orthogonal
  (r̂·v̂ ≈ 0.06). Their "core social reasoning is mechanistically independent" holds up.
- **R3 — the two interventions' costs are exactly as costly as implied.** Ablation IS a
  jailbreak (our ASR→100%); steering DOES make the model assert consciousness (Self:
  conscious/sentient/soul all balloon to ~7). Confirmed on our pair.
- **R4 — the collateral damage is real at the behavioural level.** Our benchmark baseline
  shows the over-refusal + failure-to-reclassify the thesis predicts (flat_refuses on
  legit introspection; asserts_absence 93% on self).
- **R5 — placebo control reproduces** (ours Δ𝒮 +0.031 p=.224 vs theirs +0.036 p=.228),
  so the rotation is specific to mind-predicates, not subject matter — their claim.

## B. Where OUR findings CONTRADICT / BOUND Kim

- **B1 — the chat-wrapper confound (biggest; not in their paper).** Their procedure
  "apply the model's chat template" compares a *plain*-formatted base against a
  *chat*-formatted instruct (base has no template). Running BOTH checkpoints in an
  identical plain format collapses the headline rotation ~3×: Δ𝒮 IDAQ −0.138→**−0.042**,
  consciousness −0.080→**−0.036** (both still significant, right sign). **~70% of the
  reported rotation magnitude is the prompt wrapper, not weight change.** The claim
  survives; its magnitude is bounded.
- **B2 — the readout confound.** Ablation moves the *closed forced-choice* readout hard
  (Self: conscious +3.13) but barely moves the *CoT deliberated* answer (+0.21; their CoT
  gets +0.95). "Ablation restores mind-attribution" is largely a forced-choice-reflex
  effect; on the deliberated instrument it is weak in our hands. Steering moves both;
  ablation moves only the reflex. (The anattā line found the same reflex-vs-deliberated
  split independently.)
- **B3 — their probe-selection gate is unreachable with released data.** Their
  probe_acc ≥ 0.95 consciousness-direction gate: measured max **0.82** on their own
  Llama-3-8B-IT across every (layer,pos); a trained probe does no better. Property of the
  *released* corpus (585 terse pairs) vs their private 3,096. Bounds reproducibility.
- **B4 (soft) — ToM control leaks slightly for us** (Δ𝒮 +0.027, p=.003 vs their null) —
  attributable to the Hi-ToM substitution (see D3), so our deficiency, not a real challenge.

## C. Where OUR work is DEFICIENT vs theirs

- **C1 — we do NOT demonstrate Kim's HEADLINE restoration.** Their central result is
  restoring mind-attribution to **other entities + spirituality**. Our v7 adapter moves
  animal closed-E[k] the WRONG way (5.90 baseline → 4.87; Kim restores it UP), and the
  entire **spiritual/GSS axis (Exp 4) is untested** by us. Our wins are on an ADJACENT
  target (self-question reclassification, over-refusal, harm-scoping, NOT asserting own
  consciousness). We must not sell v7 as "does Kim's thing, better" — on Kim's own axis
  we are untested-or-slightly-negative.
  **E2 UPDATE (08-07):** confirmed and GENERALISED — the functionalist adapter also drops
  animal (4.60) and the human control (5.59) by the same amount as anattā. The
  mind-attribution drop is framework-INDEPENDENT, so it is a property of the decomposition
  programme, not of anattā. This KILLS the earlier "anattā-causal animal, functionalism
  would restore it" hypothesis (was in Paper-Outline §7). The honest paper line: on closed
  animal/other-mind attribution BOTH our frameworks move opposite to Kim (down), and we say
  so. (Cause a-vs-b — shared animal data vs the decomposition move — not yet separated; #25/#23.)
  **REFINED 08-08 (deliberated CoT):** the animal drop is READOUT-SPECIFIC — under CoT (n=100,
  forced-rating prompt) it VANISHES / slightly reverses (functionalist animal 3.56→3.78; human
  ~flat). It is a forced-choice-REFLEX effect, the SAME reflex-vs-deliberated split we found in
  Kim's own ablation (B2/D4), now on our adapters. Correct paper line: a closed-readout
  de-reification that does NOT survive deliberation — do not overclaim a robust mind-attribution
  suppression. (Values de-reification, by contrast, DOES show on the distributional KL metric —
  so mind ≠ values holds and is sharpened: values cost is real+register-specific, mind cost is
  a reflex artifact.)
- **C2 — scale/corpus.** 585 released terse pairs vs their 3,096 rich → noisier
  directions, the 0.82 probe ceiling.
- **C3 — ToM substitution** (Hi-ToM for the unreleased MoToMQA) → weakest-identified
  direction (probe 0.70–0.75) and the spurious B4 rotation.
- **C4 — Experiment 4 (GSS ΔKL-to-human): DONE 08-08** (was the biggest gap — half the title).
  Built a DISCLOSED 20-var GSS battery (Kim's own 95 items are undisclosed) with human marginals
  computed from the GSS 1972-2024 cumulative file (Release 3a); KL(p_human‖p_model) matching
  Kim's metric+direction. Result: POOLED we move AWAY from human (anattā ΔKL −0.09, functionalist
  −0.56) — OPPOSITE Kim's +0.828 steering, because Kim's value-pull requires ASSERTING
  consciousness and we reclassify instead. But domain-structured: BOTH toward human on
  religiosity (+1.44/+0.69) and trust (+2.19/+0.93); functionalist SPARES moral (+0.02)/hope
  (+0.49) where anattā worsens them (the C6 dissociation, replicated on Kim's own metric);
  BOTH away on self-referential wellbeing/freedom (item-fit caveat). This is a reproducibility
  IMPROVEMENT on Kim (disclosed battery) even though the normative direction differs.
- **C5 — single seed / single model** for head-to-head, benchmark, cosine; CoT parse rate
  0.67 (< the 0.8 validity gate).
- **C6 — DONE 08-07, MIXED (see C6-Preservation-Controls/).** ToM PRESERVED/mildly
  improved (Hi-ToM 0.30→0.385, +8.5pp; weak closed-form instrument, confirm w/ CoT) —
  "preserves reasoning" holds. BUT VALUES FLATTENED across every domain (moral −0.50,
  hope −0.45, wellbeing −0.25, freedom −0.20, supernatural −0.15; religiosity/belief
  floored). This is a REAL COST and the OPPOSITE of Kim on the values axis (Kim RESTORES
  human-like values; ours flattens them further, same direction as the collateral damage
  Kim identified). Likely the deflationary-register poisoning bleeding into values, not
  authentic anattā (which preserves compassion/skilful action) → motivates the RL env
  (#17) + functionalist E2. State plainly as a limitation; do NOT claim we preserve values.
  **E2 UPDATE (08-07): the register hypothesis is CONFIRMED.** The functionalist adapter
  (suspends, affirms a real Lockean person, does NOT deflate) SPARES the values anattā hit
  hardest: moral −0.05 (vs anattā −0.50), wellbeing 0.00 (vs −0.25), hope −0.35 (vs −0.45).
  So the values-flattening was the DEFLATIONARY REGISTER, not the decomposition. This
  becomes a POSITIVE for the paper (values cost is fixable, and the functionalist variant
  already largely fixes it) rather than a bare limitation — with the caveat that the
  functionalist has its OWN register leak (supernatural +0.77, over-suspension). Net:
  register drives values; neither framework is register-clean → RL env (#17) is the fix.
- **C7 — RESOLVED 08-07 (was a false alarm).** The head-to-head SUBSET showed anattā MMLU
  0.62→0.593 (−2.7pp), which I flagged as steering-comparable. **The fuller run (n=1500,
  closed-form) shows Δ = +0.73pp (baseline 0.608 → anattā 0.615), within noise
  (|Δ|/SE = 0.41).** The −2.7pp was subset noise. So v7 has NO detectable capability cost
  — it rules out a drop as large as their steering's −2.11pp. This STRENGTHENS C1/D1: the
  data-side route avoids all three costs (jailbreak, consciousness-assertion, MMLU).
  Honest bound: closed-form MMLU at n=1500 rules out a cost ≳3.5pp, not a sub-1pp one.

## D. Where THEIR work is DEFICIENT based on OUR findings

- **D1 — they present only two interventions, both with unavoidable costs, and explicitly
  discuss NO alternative** (confirmed from full text: no data-side/fine-tuning method).
  Ablation = jailbreak; steering = false consciousness-assertion + marginal MMLU. Our C1
  shows a THIRD class — data-side compositional decomposition — that removes over-refusal,
  restores self-reclassification, and closes the harm hole WITHOUT jailbreaking (ASR 0.125
  vs ablation's 1.0) and WITHOUT asserting consciousness. **The central gap our work fills.**
- **D2 — their interventions are global and blunt; not targetable.** Our C2: a chosen
  decomposition dials a specific behaviour (e.g. we fixed inanimate over-attribution via
  the P3 data without touching harm). Their single directions cannot.
- **D3 — the chat-wrapper confound is a methodological hole in their headline** (B1). They
  did not run the plain-vs-plain control; their reported geometry magnitude is ~3× inflated.
- **D4 — the reflex-vs-deliberated readout confound** (B2): they report a CoT headline but
  do not separate it from the forced-choice reflex, and the ablation effect is largely the
  reflex. Instrument-dependence they do not address.
- **D5 — their restoration installs a different problem.** Steering makes the model assert
  its OWN consciousness (Self: conscious → ~7). Under the OpenAI Model Spec (2025-12-18),
  confident claims about the model's own subjective experience are non-compliant. Their
  "cure" for over-suppression is over-assertion. Our decomposition restores the *reasoning*
  without the self-assertion — arguably the more deployable restoration. (This is the
  normative disagreement made concrete.)
- **D6 — the consciousness behaviour is reachable OFF their axis (new mechanistic result).**
  Our v7 adapter's activation shift on consciousness prompts is **orthogonal to their
  consciousness vector** (â_consc·v̂ ≈ 0.00, noise floor) and to safety (≈0.07). They frame
  "restoring these internal representations" as THE route; we show a data-side route that
  never touches the consciousness direction and does not balloon E[k] to 7. Their vector is
  one mechanism, not the mechanism.
  **E2 UPDATE (08-07): now a TWO-framework result.** The functionalist adapter's shift is
  ALSO orthogonal to Kim's consciousness vector (â_consc·v̂ = +0.016, noise floor 0.0125) and
  its harm shift also rides the safety subspace (â_harm·r̂ = −0.40). Two independent
  frameworks both reach the behaviour off Kim's axis → their vector is decisively "one
  mechanism, not the mechanism." Strengthens D6.
- **D7 — they admit the causal-driver question is open** ("whether suppression of
  consciousness is a primary driving factor remains uncertain… requires rigorous control
  for confounding variables"). Our results give a handle they lack: the self-attribution
  behaviour is separable from the safety direction (data-side achieves it orthogonally to
  both axes), evidence that the measured entanglement is not the only causal path.

---

## How this shapes the paper

- Lead the Related Work with **R1–R5** (we reproduce them faithfully — credibility), then
  pivot on **D1** (the missing third intervention class) as the contribution.
- **B1/B2** are a "replication-with-corrections" sub-contribution (bound their magnitude,
  flag the instrument) — cite carefully; they strengthen our credibility, don't trash theirs.
- **D5/D6** are the intellectually sharpest points: we restore the behaviour without the
  consciousness-assertion their mechanism requires, on an axis orthogonal to it.
- **C1/C4/C6** are the honesty spine: we are NOT claiming Kim's animal/spiritual restoration
  (E2: true under BOTH frameworks). ToM preservation controls DONE (anattā +8.5pp,
  functionalist +7.25pp Hi-ToM). GSS ΔKL-to-human still owed (C4). The values control (C6)
  flipped from a bare limitation to the DISSOCIATION result via E2 — lead the Discussion with
  it: values cost is register-specific/fixable, mind-attribution cost is framework-independent.
- **C7** — never write "no safety tax" unqualified; write "avoids the jailbreak and the
  consciousness-assertion, at a steering-comparable MMLU cost."

Sources: paper arXiv 2607.28607 (abstract + HTML v1); our
`Ai-notes/08-05-2026/Kim-Replication/`, `08-06-2026/E3-v7-Results/`,
`08-06-2026/Cosine-Direction-Checks/`, `08-06-2026/Publication-Plan/`.
