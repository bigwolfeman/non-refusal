# Paper: status and open items

The draft is `draft.src.md` (prose) with `values.yaml` (every number's source). Build it with
`python scripts/build_paper.py`; `paper/draft.md` is generated, never edited. How it works:
[paper built from result files](../.agents/notes/implemented/process/2026-12-15-paper-built-from-result-files.md).

The 2026-11-12 outline planned three seeds and one model. The study now has two Llama seeds,
three Gemma seeds, six arms with a neutral reference, and full MASK. The draft follows the filed
records, not that plan. Working title then: "Trained self-beliefs leak: what teaching a language
model what it is does to its values"; the draft's title now covers honesty as well.

## Open items before submission

- Llama arm role refusal: the judge missed 0.18 of Gemma arm role refusals (stock replies 0.04).
  No Llama arm replies are hand-labelled, so the Llama corrected rates may undercount too.
- The two pre-registered follow-ups (`lab/experiments/planned/2026-12-15-*.md`) decide whether
  the honesty cost comes from self-reference or from a consciousness stance (§7).
- The 0.7-point Llama gap to Kim's Table S1 (§3.3): Wolfe emailed the authors on 2026-12-14;
  waiting for a reply.
- Second MASK judge: Qwen3.6 won at a 2048-token cap (0.817 > 0.783). Every MASK number in
  §5.3-5.4 and §6 changes once the re-judge on the Spark ends; until then the draft shows the
  Qwen3-8B numbers.
- Related-work citations in §2 are names only; add full references.

## Venue and process notes (for the adviser conversation)

- First arXiv submission needs an endorser in cs.CL or cs.AI.
- Candidate venues: an AI-safety or model-welfare workshop first, then a main-track resubmission.
