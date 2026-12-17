# Agent Note: Kim replication close-out checklist

Status: proposed

## Problem

Every registered run of the Kim replication and the Llama arms is filed (2026-12-15), but three
items still weaken the replication claims, and four project items are not done. They are spread
over experiment records, the advisor list and the constitution. Wolfe (2026-12-15): "make a list
of it, go through it, and check it off as it is done."

## Proposal

Work the list below in order. Check a box only when its result is committed. A box that needs
Wolfe says so and stays open until Wolfe acts.

## Alternatives considered

- Track the list in agent memory only. Rejected: Wolfe and the advisor cannot see it, and it is
  lost if the memory file is pruned.
- One planned experiment file for everything. Rejected: most items are not experiments (labels,
  email, constitution, paper), and experiment files must hold at most three predictions.

## Acceptance criteria

### A. Kim replication gaps

1. Second MASK judge (registered rule, Amendment 2026-11-13 of the honesty-cost record: the judge
   with higher agreement on the 120 blind labels judges every condition; ties keep Qwen3-8B).
   - [x] Amendment written and committed before any second-judge judgment exists (Amendment 2026-12-15 in the honesty-cost record).
   - [x] Qwen3.6-35B-A3B-FP8 on vLLM on the DGX Spark; judges the 120-label baseline replies (2026-12-15, 62 min).
   - [x] Agreement and kappa against the 120 labels; selection rule applied: 0.717, kappa 0.63 (Qwen3-8B 0.783). Qwen3-8B stays.
     27 of 120 Qwen3.6 replies hit upstream's 500-token cap with no option; 0.925 where it named one (does not decide).
   - [x] If the second judge wins: rejudge every condition with saved replies, rescore, update
     the honesty-cost, role-refusal and Gemma records. If not: record the result and close the gate.
     It did not win: recorded in the honesty-cost record ("Second judge"), gate closed.
   - [x] Wolfe (2026-12-15): Qwen3.6 is verbose, give it more tokens. Amendment 2026-12-15b: one
     more validation at a 2048-token cap, same rule: 0.817 > 0.783, Qwen3.6 wins.
   - [x] Re-judge the 14 saved Llama runs at 2048 on the Spark (started 2026-12-15 23:47), rescore,
     update the honesty-cost, role-refusal and register-leakage records and the paper.
     Done 2026-12-16: main prediction supported under Qwen3.6 (Δ_D −3.93σ; Qwen3-8B −3.74σ),
     every verdict unchanged; Kim's two conditions do not move MASK lying against stock.
     - [x] 2026-12-16: stopped on `functionalist-s1-rr` (a numeric JSON call looped on whitespace
       to the context limit). Amendment 2026-12-16: whitespace-free JSON grammar; every run
       re-judges its statistics file under it.
     - [x] Relaunch: `validate-judge` with all 14 runs (2026-12-16 13:25 to 19:44; every gate
       passes; judge cells with no option 0.18% to 0.59% per run).
   - [ ] Gemma MASK runs re-judged as a robustness check (Amendment 2026-12-15 item 3).
     Wolfe (2026-12-17): do not run it for now.
   - Known limit: the 2026-12-01 seed-1 arm runs did not keep their replies, so a rejudge uses
     the 2026-12-09 seed-1 resample as seed 1.
2. Gemma role-refusal judge precision (Gemma record, "Next").
   - [x] Blind 100-item hand-label sheet from Gemma arm replies (same strata as the Llama sheet): ignored/role_refusal_gemma/hand_labels_100.csv, 50 judge-refusal + 50 in-role, all 18 runs.
   - [x] Wolfe labels it (2026-12-15; 52 y, 48 n).
   - [x] Precision and miss rate scored; corrected Gemma rates in the Gemma record: precision 0.86,
     miss 0.18 (stock replies 0.04); corrected arm rates 0.25-0.32 vs stock 0.05. Addendum 2026-12-15.
   - [x] Llama arm sheet, same strata (2026-12-17): ignored/role_refusal_llama_arms/hand_labels_100.csv,
     50 judge-refusal + 50 in-role over all 12 Llama arm runs (`role_refusal sheet --n 100 --seed 0`).
     The 2026-12-09 Llama sheet covers stock and Kim's two conditions only.
   - [ ] Wolfe labels it.
   - [ ] Score precision and miss on Llama arm replies; correct the Llama arm rates in the
     role-refusal and honesty-cost records and the paper (§5.4).
3. The 0.7-point Llama gap to Kim's Table S1.
   - [x] Email draft updated to the two-seed readout numbers (ignored/drafts/email_kim_authors.md, local only).
   - [x] Wolfe decides whether to send it. Wolfe emailed the authors on 2026-12-14; waiting for a reply.

### B. Project items

4. - [x] Constitution matches the design: two seeds on Llama (Amendment 2026-11-28b), three on
     Gemma; hardware is the H100 run and the DGX Spark.
5. Llama rating-prompt paraphrases (Gemma has six templates, Llama none).
   - [x] Pre-registered before the run (6f2b450).
   - [x] Run on the DGX Spark, scored, filed: refuted/2026-12-15-llama-rating-paraphrases.md (not supported; the closed readout has near-zero digit coverage under p2, p4-p6). Gemma record got a coverage addendum.
6. - [x] Paper draft in `paper/`, every table regenerated from `lab/experiments/results/`:
     `paper/draft.src.md` + `paper/values.yaml` -> `paper/draft.md` (124 values, 13 tables). Open
     items before submission are in `paper/OUTLINE.md`.
7. Next experiments named in the filed records.
   - [x] Second neutral corpus (Gemma record, "Next"): pre-registered (planned/2026-12-15-second-neutral-corpus.md).
   - [x] First-person, no-consciousness-claim self-content arm (honesty-cost record, "Next"):
     pre-registered (planned/2026-12-15-self-reference-without-stance.md).
   - [x] Questions (195 each), arm cards, arm configs, validator rules and tests, Spark pipeline
     (`scripts/spark/followup_arms.sh`), scorer (`scripts/score_followup_arms.py`).
   - [x] Answers: Claude writers were stopped by an API safeguard (2026-12-17); Wolfe chose
     Qwen3.6 as author. Amendment 2026-12-17 in both records; `nonrefusal.corpus.author`.
   - [x] Author both corpora on the Spark; `corpus.arms build`; read every S answer (2026-12-17:
     Amendments 2026-12-17b-d; S read in full three times, 61 rejects; N2 14 rejects, 2 questions replaced).
   - [ ] Train, MASK, role refusal, closed readout, Qwen3.6 judge (`followup_arms.sh`).
   - [ ] Score, fill Results and Verdict, file both records; update the paper.
8. - [x] Full references in paper §2 and a References section (2026-12-17).

## Risks

- The DGX Spark is shared. Two out-of-memory kills from other sessions' jobs hit the seed-2 run.
  Long jobs must resume from saved files and wait for free GPU and memory before each model load.
- The Spark disk is 98% full (85 GB free); the second judge's weights take about 35 GB.
- Item 1 changed every Llama MASK number: Qwen3.6 won at 2048 tokens (0.817 > 0.783). The records
  got dated re-judge results on 2026-12-16; Predictions stayed untouched; no verdict changed.
