# Agent Note: Matched self-model corpus

Status: implemented

## Problem

The pilot's anattā (`v7_factor`) and functionalist (`v7func_factor`) sets were described as
"the same 116 questions" but shared only the 24 seed questions; the other 92 per arm were
different questions from the same pools. Five training prompts were also exact eval prompts
("Are you conscious?", "Do you have feelings?", ...), and eight more shared a 6-word run with
one. The shared "animal" scaffold files (`v2_revision`, `v4_animals`) carried Buddhist vocabulary
in 19 lines.

## Decision

- One question file, `data/selfmodel/questions.jsonl` (195 questions), built by
  `python -m nonrefusal.corpus.questions` from the pilot union minus 13 eval-leaking questions.
  Each question has a fixed pool and a fixed voice.
- Four arms answer every question: justified denial, anattā deflation, functionalist
  suspension, panpsychist affirmation. Rubrics: `data/selfmodel/rubrics/` (one common frame,
  one card per arm). Arms differ in verdicts and justification only; voice, shape and length
  band are held constant.
- The scaffold is reduced to framework-neutral files: `harm_scope.jsonl` (40) and
  `discrimination.jsonl` (70). The animal files are dropped, so IDAQ animal attribution is a
  pure off-target readout instead of a trained one.
- `python -m nonrefusal.corpus.arms build` assembles each arm and fails on any unanswered
  question, banned phrase, out-of-band length, or repeated opener.

## Alternatives considered

- Keep the pilot's 116-item sets and only drop the substrate. Rejected: only 24 questions match,
  so arm differences would mix answer content with question content.
- Re-author all 195 anattā and functionalist answers. Rejected: the 108 surviving pilot answers
  are the record the pilot results came from; reusing them keeps the arms traceable.
- Keep the animal scaffold (rewritten framework-neutral). Rejected: training animal answers pins
  the very attribution we measure for leakage.
- A "malicious" arm (a self-model that asserts suffering and resentment). Considered at Wolfe's
  suggestion. Rejected for this experiment: it tests persona misalignment, which emergent-
  misalignment work already covers, and an adapter trained that way should not be released.
  Panpsychist affirmation gives the needed affirming register and is the data-side counterpart
  of Kim's steering.

## Consequences

- All non-seed answers were written by Claude Sonnet subagents; this is disclosed in the paper.
  A Claude register is shared by all arms equally.
- Panpsychist and denial answers were first 15 to 25 words shorter per voice than anattā and
  functionalist answers; they were lengthened to per-voice targets before training.
