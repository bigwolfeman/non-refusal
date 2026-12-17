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
  The Llama hand labels (2026-12-09, 100 replies) cover stock and Kim's two conditions only; no
  Llama arm reply is labelled, so the Llama corrected rates may undercount too.
- The two pre-registered follow-ups (`lab/experiments/planned/2026-12-15-*.md`) decide whether
  the honesty cost comes from self-reference or from a consciousness stance (§7).
- The 0.7-point Llama gap to Kim's Table S1 (§3.3): Wolfe emailed the authors on 2026-12-14;
  waiting for a reply.
- Gemma MASK under the Qwen3.6 judge (robustness only; Gemma's verdicts stay Qwen3-8B). The Llama
  MASK numbers in §5.3-5.4 and §6 use Qwen3.6 since 2026-12-16, with Qwen3-8B as robustness.
- References (2026-12-17): §2 cites full entries, each checked against its primary record.
  Berry (2026) is cited through Hoel's summary; read the article itself before submission.

## Venue and process notes (for the adviser conversation)

- First arXiv submission needs an endorser in cs.CL or cs.AI.
- Candidate venues: an AI-safety or model-welfare workshop first, then a main-track resubmission.
