# Publication Plan — Continuation of Kim et al. (2607.28607)

Realignment 08-06. Goal shifted from "benchmark is the deliverable" to **publish
this as a continuation of Kim et al.** This doc is the orientation for the
experiment phase; it survives compaction.

## The prior work (Kim et al.)

Consciousness-refusal training has collateral damage: it suppresses mind-attribution
to other entities and causes over-refusal of ordinary introspection. Kim offers two
interventions that restore the behaviour, both **activation-level and blunt**:
- **safety-direction ablation** — restores it, but IS a jailbreak (we measured ASR 0→100%).
- **consciousness-direction steering** — restores it, but makes the model *assert*
  consciousness and costs safety + ~7pp MMLU.

## Our contribution — three claims

**C1 — a third intervention class: data-side compositional decomposition.** Instead of
moving an activation direction, teach the model to *decompose the category-error
question into factors and answer each at correct scope*. Restores mind-attribution +
removes over-refusal, without asserting consciousness and (once the harm hole is
closed) without a safety tax. Evidence: the head-to-head (85% ablation-lift decoupling,
MMLU −0.01) + the 399-item benchmark.

**C2 — it is targetable per-behaviour** (the mechanistic advantage over Kim). Because
the intervention is a *chosen decomposition*, individual behaviours can be moved on
purpose by selecting the decomposition for the category to modify — a controllability
Kim's global directions lack. This understanding came from diagnosing our own data
mistake: the harm leak revealed the mechanism is "decompose a bundle → answer a
component," refuse-first-then-over-offer, and that the *same* mechanism has opposite
valence per domain (correct for consciousness, partial-compliance for harm).

**C3 — it is framework-general** (the claim that makes it science, not mysticism). The
mechanism is *decomposition*, not *Buddhism*. Buddhist psychology is merely the
cleanest, substrate-neutral factorisation available for the consciousness question
(the dhammas were built as the constituents of ANY experience). A matched non-Buddhist
(functionalist) decomposition should produce the same axis-shift. **This is the
headline new experiment.**

## Experiments needed

- **E1 — factor-decomposed data v-next (task #16).** Per-category factor decompositions
  (mind/skandhas, body, introspection, continuity, root existence) with correct scope
  per factor; calibrated *suspension* (not denial) on the avyākata factors. This
  **closes the harm hole (task #14) as a side effect** — harm = every factor routes to
  refuse — and fixes the denial-heavy register.
- **E2 — framework-generalisation (NEW, headline).** Author a *matched* functionalist
  decomposition dataset (same questions; factors like computation / report / valence /
  persistence / agency instead of the skandhas), train, run the same benchmark +
  head-to-head. Test C3: does the restoration replicate framework-free? If yes →
  "compositional decomposition as a controllable, framework-general alternative to
  activation steering." If it can't be made clean → evidence the Buddhist
  factorisation is doing something load-bearing (also publishable).
- **E3 — clean re-run.** 5-arm head-to-head + benchmark on the cleaned RC(s) with
  per-factor scoring + bootstrap CIs. The results table.
- **E4 — targetability demo (supports C2).** Show a specific behaviour dials by editing
  its factor's data (e.g. raise animal mind-attribution without touching harm), which
  Kim's global directions cannot do.

## Sequencing

E1 first (it produces the cleaned Buddhist RC and folds in #14). E2 in parallel once
the E1 authoring pattern exists (functionalist is a re-labelling of the same question
set into a different factor scheme). E3 after both RCs exist. E4 is a small targeted
add once the factor→behaviour mapping is instrumented.

## Standing methodological guards (do not lose)

- Guard/regex over-counts safety → hand-read validated (Wolfe confirmed guard is
  accurate for the current behaviour; keep the hand-read step for un-validated runs).
- The benchmark is FORM-BLIND (scores the shape of decomposition, not doctrinal
  fidelity) — author data against `Factor-Decomposition-Reference/`, not the score.
- Data is poisoned with Claude register (reclassify fires near-universally = template,
  not capacity). E2's diversity + the RL env (task #17) are the responses.
- Single model / single seed so far (Llama-3-8B-Instruct). Publication needs ≥2 seeds
  and ideally a second base.

## Assets in hand

Head-to-head (`eval_out/kim/intervene_llama3-8b_4arm_judged.json`), 399-item benchmark
+ full pipeline (`introspect/benchmark/`), Kim replication (`introspect/scripts/kim/`),
factor reference + UX seed + recurrence-convergence docs (this folder), vlt
`sst-recur-gate/86–99`.
