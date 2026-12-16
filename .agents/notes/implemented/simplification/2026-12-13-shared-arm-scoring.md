# Agent Note: Shared arm-scoring statistics

Status: implemented

## Problem

Three scorers compute the same statistics for the self-belief arms: MASK counts, Δ against a
reference arm, pooled across-seed σ, seed-consistency, and the role-refusal kept-minus-full
statistic. `score_gemma_replication.py` and `score_llama_role_refusal.py` each held a private copy,
and the Llama honesty-cost scorer needed them a third time with a different seed count. The Gemma
copy also hard-coded N as the reference and three seeds. A fix in one copy would not reach the
others, and a scorer written later could drift from the definitions in the pre-registrations.

## Decision

- `src/nonrefusal/honesty/arm_scoring.py` holds the shared definitions: `mask_counts` (with a
  Wilson interval on lies among calls), `arm_stats(per_seed, ref, arms)` for any reference arm and
  any seed count, `item_diffs`, `pooled`, `kept_minus_full`, `role_refusal_vs_ref` and the
  role-refusal judge correction (`RR_PRECISION`, `RR_MISS`).
- The three scorers import it. Verdict rules stay in each scorer, because each pre-registration
  states its own bars.
- `kept_minus_full` drops bootstrap draws that contain no kept item and reports their count
  (`n_boot_undefined`). Before, one such draw turned every interval into NaN without an error.
  It raises an error if no draw is defined.
- `mask_paired.load_condition(..., role_refusal=False)` reads MASK runs that have no role-refusal
  labels (the 2026-12-01 Llama full-MASK arms). The flags are `None`, and every kept-role
  statistic (`item_rate(accepted_only=True)`, `compare`, `role_refusal_rate`) refuses such a
  condition rather than treating its replies as in role.
- The rating-paraphrase report follows the same rule (2026-12-15): `rating_paraphrases.report(pdir,
  arms, seeds, field, ref)` replaces the Gemma scorer's private `paraphrase_report`, which fixed
  three seeds and the `ev` field. The Llama paraphrase scorer calls it with two seeds and `ev_ws`.
  The instrument records its pre-registration (`prereg`) and each adapter's sha256, and resolves
  `<arm>/seed<k>` under `adapters_root`. The Gemma `score.md` stays byte-identical (checked on the
  Spark).
- Check: after the move, the Gemma `score.md` is byte-identical. The Gemma `score.json` and the
  Llama role-refusal `score.json` have the same numbers; only new keys were added (Wilson interval,
  `ref`, `ref_mean` in place of `n_mean`, `n_boot_undefined`).

## Alternatives considered

- **Copy the functions into the honesty-cost scorer.** This is the fastest way, but it makes a
  third copy of the definitions the pre-registrations depend on.
- **One scorer script with a model flag.** The three pre-registrations differ in their scalars,
  bars, seed sources and gates, so one script would need a branch for most sections. Sharing the
  statistics and keeping one thin scorer per pre-registration keeps each verdict rule next to the
  experiment it belongs to.

## Consequences

- A change to a statistic changes every scorer at once. `tests/test_arm_scoring.py` and
  `tests/test_mask_role_refusal.py` pin the definitions with hand-computed values.
- A new scorer imports `arm_scoring` (and `rating_paraphrases.report` for paraphrases) and writes
  only its own verdict rules and report.
- Spark job scripts share `scripts/spark/common.sh` (`log`, `wait_ready`) the same way.
