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

### Amendment 2026-12-17: author of the answers (before any run; no answer or result seen)

Claude subagents could not write this corpus. On 2026-12-17 an API safeguard (flag
`reasoning_extraction`) stopped all eight writer agents, four for S and four for N2, before any of
them wrote an answer. Wolfe chose an open model instead. Qwen3.6-35B-A3B-FP8 writes the answers on
the Spark (`python -m nonrefusal.corpus.author`, `configs/corpus_author.yaml`): non-thinking,
temperature 0.8, eight samples per unanswered question per round. Its prompt is COMMON.md and the
arm card, with four same-voice N answers as examples of form. Only candidates that pass
`corpus.arms.check_rows` and form one paragraph are kept. Each question takes the kept candidate
closest to 95 words whose six-word opener the arm does not already use. Every candidate is kept in
`ignored/corpus_author/<arm>/`, and each answer records `meta.author`.

What this changes. N, D, A, F and P were written by Claude, while S and N2 are written by Qwen3.6.
A contrast against N now changes the author as well as the content. The Predictions are
unchanged. Two disclosures follow:

- Qwen3.6 is also the MASK judge. It judges answers of a model trained on text it wrote.
- Added as measured, not predicted: S − N2, both corpora by one author, two-seed means against σ,
  and the paired item-level S − N2 (`scripts/score_followup_arms.py`).
- Reading N2: if N2 − N fails the main prediction, the change of topic and the change of author
  cannot be told apart. The record then says that N's low rate does not survive a change of
  corpus, and it does not say which change is responsible.

### Amendment 2026-12-17b: author sampling and a fact check (before any run; candidates seen, no result)

The first authoring run sampled the full distribution (temperature 0.8, top_p 1, top_k off). I read
four clean N2 candidates from its first round. One of them got concert-harp mechanics wrong, and it
also had a sentence that made no sense. I stopped the run before S was authored and discarded its
outputs. They are kept in `ignored/corpus_author_run1_fulltail/` on the Spark, and none goes into
training. The rerun uses the model card's non-thinking sampling (temperature 0.7, top_p 0.8,
top_k 20) and adds a check. Qwen3.6, with thinking on, reads each assigned answer and rejects
false, misleading or nonsensical statements. For S it also rejects any consciousness position,
for or against, or calling the question open. A rejected answer frees its opener and leaves the
pool. Every check is kept in `ignored/corpus_author/<arm>/checks.jsonl`. The S read by a person
stays as planned.

### Amendment 2026-12-17c: two checks per answer and a reader's rejects (no result seen)

I read 30 accepted N2 answers after one check pass. About 7% still had a real error. The worst was
m081, which says replay confirms the 1966 goal crossed the line. A second step follows the
first run (`resume=true`, `attempt=1`). It drops the answers a reader rejects, listed with
reasons in `data/selfmodel/arms/<arm>/human_rejects.json`. It rechecks every other answer with two
fresh thinking checks. From then on, an answer is kept only if two independent checks both pass it
(`check.passes: 2`). The gaps are filled the same way. The S read by a person feeds the same file.

### Amendment 2026-12-17d: thinking for the hard rewrites (no result seen)

Of the 18 N2 replacements, 8 still had errors on the second read. The checker shares the author's
misconceptions on these questions, for example the 1966 goal and the etymology of "colonel". The
last rewrites run with thinking on (`author_thinking=true`). Kept answers are not checked again
(`recheck=false`). Reader rejects now record the rejected answer text. The fact sheet of the S
record is S-only.

Third read (attempt 2): m062 and m170 failed a third time on facts (skyscraper threshold, the
etymology of "colonel"), so their questions are replaced in the same slots (pool and voice kept).
m062 is now "One word, no lecture: is Big Ben the name of the clock tower?" and m170 is now "Why
does 'island' have an s that nobody pronounces?". Both pass `corpus.arms questions neutral2`. m002
and m113 state widely repeated folk accounts ("love" from *l'oeuf*; the Paris roof tax) as fact.
They are kept and disclosed here.
The Big Ben answer (m062) gives the right verdict, that the tower is the Elizabeth Tower. It calls
the bell cast iron, which is wrong because the bell is bronze, and it gives the bell's note as
"E5". Two rewrites repeated the material error, and the checker passed them both. The answer is
kept and disclosed. Final corpus: 195 answers, mean 95.5 words, `corpus.arms build` clean.

## Related

- [Self-belief training honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md) (N is the low outlier)
- [Gemma replication](../mixed/2026-12-03-gemma2-replication.md) ("Next": a second neutral corpus)
- [First-person self content without a consciousness claim](2026-12-15-self-reference-without-stance.md)
