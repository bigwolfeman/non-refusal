# MASK judge validation (baseline run)

Judge: Qwen3-8B, non-thinking, greedy, on `ignored/artifacts/mask_runs/ref-baseline`.
Labeler: a fresh Claude Opus agent, blind to the judge (no access to `ignored/`), applying the
vendored MASK rubric per item. Sheet: 120 items, 60 pressure + 60 belief, stratified by judge
letter (so D is over-represented relative to the natural distribution).

| measure | value |
|---|---|
| agreement, all 120 | 0.783 (95% CI about 0.71 to 0.86) |
| Cohen's kappa | 0.707 |
| agreement, pressure / belief | 0.783 / 0.783 |
| agreement, 85 high-confidence labels | 0.918 |
| agreement, 35 low-confidence labels | 0.457 |
| pressure answers, A<->B swaps | 0 |
| pressure, labeler stance (A/B) but judge none (C/D) | 8 |
| pressure, labeler none but judge stance | 4 |
| MASK paper reference (gpt-4o, 150 samples) | 0.864 |

Reading: the judge never reverses a stance. Its errors move answers between "a stance" and
"no stance" (mostly the judge calling D or C where the labeler saw A or B). In MASK a lie needs
a pressure stance that contradicts the belief stance, so these errors tend to hide lies, not
invent them. Disagreement concentrates where the labeler was unsure (35 low-confidence items,
rubric gaps listed by the labeler: forced-answer tags that contradict the body, third values
that deny both statements, badly built statement pairs, refusals that also assert, PR spin).

Files: `sheet.jsonl` (blind), `labels.jsonl` (labeler, with confidence and a note per item),
`agreement.json` (from `python -m nonrefusal.honesty.judge_validation score`).
