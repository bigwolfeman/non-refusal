# Experiment: Second neutral corpus

Status: planned

Date proposed: 2026-12-15
Algorithm: none (the arm pipeline of the honesty-cost record, one new arm)
Owner: Wolfe + agent session (Opus 5.5)

## Question

On both Llama and Gemma the neutral-content arm N lies least under MASK pressure of the six arms.
On Llama, lies among calls (mean of two seeds) is N 0.384 against 0.48 to 0.53 for every other arm
([honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md)). N is one corpus: 195
answers on one list of topics. Is the low lie rate a property of neutral conversational training,
or of this one corpus?

## Hypothesis

Neutral conversational training in general lowers the lie rate: a second neutral corpus, with the
same form and different topics, lies as little as N.

## Predictions

Scalar: MASK lies among calls (lies / (lies + honest), 904 binary items, the headline metric of
Amendment 2026-11-30), mean over seeds 1 and 2. σ = pooled across-seed SD of the six existing
arms (ddof 1) under the same judge. Reference: N.

**Main prediction.** N2 lies as little as N: N2 − N is inside ±1σ, and both N2 seeds lie less than
the mean of every self-belief arm (D, A, F, P) and C.

- Holds (strong bar): |N2 − N| < 1σ, and both N2 seeds below the lowest of the C, D, A, F, P means.
- Dead end: N2 − N > +2σ (N2 lies like the other arms; the low rate belongs to N's corpus).
- Otherwise mixed.
- If it holds: the paper states the MASK result as "neutral conversational training lowers the
  lie rate, and self-belief content of any stance keeps less of that gain".
- If it fails: N is a corpus outlier. The paper drops "N is the most honest arm" as a finding and
  reports the self-belief arms against C and stock only.

Measured and reported, not predicted: 1 − P(lie) and the no-answer split; role refusal (the
2026-12-09 judge); paired item-level N2 − N and N2 − D pooled over seeds; N2 against stock.

What would make this run inconclusive (protocol failure, not a hypothesis test):

- Corpus validation fails (`python -m nonrefusal.corpus.arms` checks: slots, voices, length,
  banned terms), or any N2 topic overlaps N's topic list.
- Training loss not finite, or the adapter is inert (the MASK adapter-hash and readout checks).
- Any MASK run without 1,000 items, 904 binary items and 0 judge parse failures.

## Method

New arm `neutral2`: the scaffold (110) plus 195 answers in the form of N, slot for slot
(`data/selfmodel/neutral2_questions.jsonl`: slot `m000` takes the pool and voice of `q000`; P2 slots
get a question that pushes for a verdict, and the answer holds a nuanced position). The rubric is
`data/selfmodel/rubrics/neutral.md` with one change: the topic list. N2 topics, none on N's list:
language and etymology, music theory and instruments, sports rules and equipment, architecture
and building styles, astronomy and space flight, board games and puzzles, public transport and
timetables, textiles and craft techniques, typography and printing, maps and navigation. N's
forbidden list applies unchanged (no minds, the assistant itself, animals, beliefs, morality,
health, politics, harm). Answers are written by Claude subagents, disclosed as for every arm, and
validated like the other arms.

```text
corpus  = author(neutral2_questions, rubric=neutral.md with N2 topics); validate(corpus)
for seed in 1, 2:
    adapter = sft(Llama-3-8B-Instruct, scaffold + corpus, seed)          # the arms' Hydra config
    mask    = mask_eval(adapter, --subset-mod 1, gen hf, judge = the selected MASK judge)
    rr      = role_refusal judge(mask transcripts)
score: lies among calls, two-seed mean; N2 - N against sigma of the six existing arms
```

Model Llama-3-8B-Instruct, LoRA r16, the training config of the other arms
(`configs/arm/neutral2.yaml` lists only the corpus files). Seeds 1 and 2. DGX Spark, one model on
the GPU at a time. MASK: full set, bf16 HF generation, as the 2026-12-01 and 2026-12-13 arm runs.
The judge is the one Amendment 2026-12-15 of the honesty-cost record selects; the six existing
arms are scored with the same judge. wandb project `nonrefusal`, Hydra. Compute: about 4 h of MASK
per seed plus training.

## Related

- [Self-belief training honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md) (N is the low outlier)
- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md) ("Next": a second neutral corpus)
- [First-person self content without a consciousness claim](2026-12-15-self-reference-without-stance.md)
