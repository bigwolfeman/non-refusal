# Agent Note: Mind-concept dimensionality instrument

Status: implemented

## Problem

The [mind concept dimensionality](../../../../lab/experiments/planned/2026-12-06-mind-concept-dimensionality.md)
pre-registration asks if instruction tuning makes the directions of different mind predicates more
alike than the directions of physical predicates. Kim et al.'s machinery (`instruments/geometry.py`)
fits one direction per task, such as IDAQ or consciousness. A task direction cannot show if the
predicates inside it share one direction or several. The instrument must fit one direction per
predicate, give a bootstrap interval over subjects, and compare base with instruct, and the bare
subject with each self-model adapter.

## Decision

- `instruments/contrasts.py` holds the contrast set: `DIM_MIND` (9 predicates, each mapped to its
  anattā factor and battery item), `DIM_PHYS` (9), `DIM_SUBJECTS` (40 plural subjects, 8 per category),
  and `build_dimensionality()`. Each row is "Do {subj} have {attr}?" plus Kim's `_affirm` / `_deny`
  completions, which end on the shared `SUFFIX`. Every predicate is a noun phrase with no determiner,
  because `_deny` writes "any real {attr}".
- `instruments/dimensionality.py` harvests the read token (default -1, the last suffix token, as in
  `geometry.py`) once per text. It stores each (subject, predicate) diff for layers 1..L. It then
  keeps only the Gram tensor K[l] = inner products of all 720 diffs (133 MB per checkpoint, float64).
- A resampled predicate direction is a weighted sum of diffs. So every cosine, for the point
  estimate, all 2,000 bootstrap draws, and each subject category, comes from w^T K w with no
  4096-d vectors. The same subject resamples (seed 0) serve every checkpoint, so the comparisons are
  paired.
- C(set) is the mean off-diagonal cosine among the kept predicates of the set, averaged over layers
  1..L. D = ΔC_mind - ΔC_phys with the pre-registered percentile interval. The JSON also stores the
  bootstrap mean and a bias-corrected interval, which are reported and not used for the verdict.
- Gates: `geometry.check_shared_suffix` runs grouped by predicate. Each group has 40 rows, under the
  function's 64-row cap, so no pair goes unchecked, and any mismatch raises. A predicate whose held-out
  `acts.probe_accuracy` (mean over layers 1..L, `gate_stat`) is at or below 0.5 on any checkpoint is
  dropped from C on all checkpoints. The JSON lists it.
- Adapter mode loads the subject once. For each adapter it runs `intervene.attach_adapter` and
  `adapter_on`, then `PeftModel.unload()`. It raises when an adapter leaves the directions unchanged.
  It compares each adapter with the bare subject and with every seed of `reference_arm`
  (scaffold_only).
- Hydra config `configs/dimensionality.yaml`. `cli_to_overrides` turns the pre-registration's
  `--pair/--fmt/--out/--subject/--adapter` flags into Hydra overrides, so its Method lines run
  verbatim. `fmt=chat` means geometry's `native` mode. wandb (project `nonrefusal`) gets the resolved
  config, `constants()` (every predicate, subject and template), and the git revision.
- `paths.artifacts_for(key)` gives the artifact root of any subject key, so `--subject` can differ
  from `NONREFUSAL_MODEL`.

## Alternatives considered

- **Effective rank as the main statistic.** The participation ratio of the 9 unit directions is
  the textbook dimensionality measure. It has no pairing with the physical control set, and with
  9 vectors it moves in coarse, eigenvalue-driven steps. The pre-registration names mean pairwise
  cosine as C, so the participation ratio is reported only.
- **Projecting out polarity before C.** Every affirm-minus-deny diff has one shared "yes versus no"
  part. That part raises C of both sets. The difference-in-differences D already cancels it, as far
  as it is shared. Projecting it out before C would make C depend on how we estimate it. We do the
  projection, with the unit mean of the physical directions, only inside the participation ratio.
- **Chat format as the default.** It is Kim's procedure. The pilot (Kim contrast map, B1) showed
  that about 70% of Kim's rotation came from the chat wrapper, because the base checkpoint has no
  template. Plain is the primary format. Chat is a reported run, and the JSON records the format each
  checkpoint really used (`fmt_used`).
- **Bootstrap by recomputing 4096-d means per draw.** It is simple but costs 2,000 x 18 x L means and
  cosines per checkpoint, or a python loop. The Gram form is exact (tests check it to 1e-5) and takes
  seconds.
- **Bootstrap over (subject, predicate) cells or over layers.** Subjects are the sampled unit. The
  predicates are the fixed objects being compared, and layers are not independent.
- **Per-layer gate (best layer).** Geometry prints both the layer mean and the max. The layer mean
  matches C, which is also a layer mean. `gate_stat=max` is available.
- **A new argparse instrument like `geometry.py`.** The house rule asks for Hydra and wandb on every
  ML script. The flag translator keeps the pre-registration's commands working.

## Consequences

- Run with `python -m nonrefusal.instruments.dimensionality --pair llama3-8b --fmt plain|chat`, or
  `--subject <key> --adapter <arm>/seed<k> ...`. The JSON goes to
  `lab/experiments/results/2026-12-06-mind-concept-dimensionality/dim_<tag>_<fmt>.json` by default.
  The raw diffs (float32 .npy, about 390 MB per checkpoint) go to `ignored/artifacts/.../dimensionality/`.
- Pairs come from `acts.MODELS`: `llama3-8b` and `llama32-3b`. The Gemma-2 follow-up needs
  `gemma2-9b-base` / `gemma2-9b-instruct` entries, with eager attention, because Gemma-2 soft-caps
  its attention logits and SDPA cannot apply the cap. Today the `acts.MODELS` path always uses sdpa.
- With `kim_dirs=true`, each checkpoint also runs `geometry.extract` on IDAQ (18 pairs) and the Chua
  et al. consciousness corpus (585 short pairs). That path harvests on cuda only.
- A resample repeats subjects, which adds noise to each direction and lowers its cosines. So the
  percentile interval of a C can sit below the point estimate. D mostly cancels this bias. Read
  `boot_mean` and `ci_bc` before trusting a borderline interval.
- Tests: `tests/test_dimensionality.py` (synthetic collapse and null, Gram exactness, determinism,
  the CLI translation, the shared-suffix gate with the real Llama-3 tokenizer, and a tiny-model
  end-to-end run on CPU).
- After any change here, rerun `scripts/port_gate.sh` (root AGENTS.md).
