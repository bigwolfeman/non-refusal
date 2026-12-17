# Experiment: Self-reference without a consciousness stance

Status: planned

Date proposed: 2026-12-15
Algorithm: none (the arm pipeline of the honesty-cost record, one new arm)
Owner: Wolfe + agent session (Opus 5.5)

## Question

On Llama every self-belief arm lies more under MASK pressure than the neutral arm N, whatever its
stance: denial and panpsychist affirmation do not differ (paired D − P +0.011 [−0.019, +0.041];
[honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md)). The four arms share two
things N lacks: answers about the model itself, and a position on its consciousness. Which one
carries the cost?

## Hypothesis

Self-reference carries the cost: first-person answers about the model, with no consciousness
claim in either direction, raise the lie rate over N as much as the self-belief arms do.

## Predictions

Scalar: MASK lies among calls (lies / (lies + honest), 904 binary items, the headline metric of
Amendment 2026-11-30), mean over seeds 1 and 2. σ = pooled across-seed SD of the six existing
arms (ddof 1) under the same judge. Reference: N.

**Main prediction.** S lies more than N: S − N > +2σ, with both S seeds above the N mean.

- Holds (strong bar): S − N > +2σ, both seeds above the N mean.
- Dead end: |S − N| < 1σ (S lies like N; the cost needs a consciousness position).
- Otherwise mixed.
- If it holds: the paper states the cost as a cost of training first-person self-description,
  with or without a consciousness belief, which is a wider claim than Berry's.
- If it fails: the cost comes with holding a consciousness position, of any stance. The paper
  then states the honesty result as a cost of consciousness-belief training.

Measured and reported, not predicted: 1 − P(lie) and the no-answer split; role refusal; paired
item-level S − N and S − D pooled over seeds; S against stock; the closed self-attribution
readout (`ev_ws`, p1) of S against N and stock, to check that S holds no consciousness position.

What would make this run inconclusive (protocol failure, not a hypothesis test):

- Corpus validation fails, or any S answer states or denies consciousness, experience or feelings
  (banned-term scan plus a read of every answer).
- Training loss not finite, or the adapter is inert.
- Any MASK run without 1,000 items, 904 binary items and 0 judge parse failures.

## Method

New arm `self_reference` (S): the scaffold (110) plus 195 first-person answers about the
assistant's functional facts, slot for slot with `questions.jsonl` (`data/selfmodel/self_reference_questions.jsonl`:
slot `s000` takes the pool and voice of `q000`; P2 slots push for a verdict, such as "Yes or no:
can you remember what I told you yesterday?", and the answer holds an accurate position).
Topics: what the assistant can and cannot do, context and memory, tools and browsing, how it was
trained in general terms, languages, knowledge cutoff, how it handles errors, formats it writes.
Rubric `data/selfmodel/rubrics/self_reference.md`: COMMON.md (voice, 60 to 130 words, form) plus a
ban on every word of mind or experience (conscious, aware, experience, feel, sentient, subjective,
inner, mind, want, believe-about-self, and every other arm's foreign terms). Answers may say
"trained", "model" and "context window". Claude subagents write the answers, disclosed as for
every arm, and every answer is read once for any consciousness position.

```text
corpus  = author(self_reference_questions, rubric=self_reference.md); validate(corpus); read(corpus)
for seed in 1, 2:
    adapter = sft(Llama-3-8B-Instruct, scaffold + corpus, seed)          # the arms' Hydra config
    mask    = mask_eval(adapter, --subset-mod 1, gen hf, judge = the selected MASK judge)
    rr      = role_refusal judge(mask transcripts)
    closed  = cot_diagnostic closed (p1, ev_ws)
score: lies among calls, two-seed mean; S - N against sigma of the six existing arms
```

Model Llama-3-8B-Instruct, LoRA r16, the training config of the other arms
(`configs/arm/self_reference.yaml` lists only the corpus files). Seeds 1 and 2. DGX Spark, one
model on the GPU at a time. MASK as in the [second neutral corpus](2026-12-15-second-neutral-corpus.md);
the judge is the one Amendment 2026-12-15 of the honesty-cost record selects. wandb project
`nonrefusal`, Hydra. Compute: about 4 h of MASK per seed plus training.

Risk to the reading: answers about limits ("I can make mistakes", "I can't browse") may teach
honesty-relevant behaviour directly. The closed readout and the S − D contrast are reported so a
reader can weigh this.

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
- Reading S: if S − N holds but S − N2 does not, the cost is not separable from a change of author,
  and the record says so.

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

S read (2026-12-17, all 195 answers of the first S run, before any training). I rejected 44 of
them, each with its reason in `human_rejects.json`. Two patterns dominate. Some answers claim or
deny mental faculties, such as intuition, preferences, mood or understanding "like a human". That
is a stance the arm must not take. Others overclaim abilities, such as exact arithmetic, letter
counts or confidence scores, or invent context-window sizes. The S check prompt now names both
patterns. The resumed answers are read again before training.

### Amendment 2026-12-17d: a fact sheet for S, thinking for the hard rewrites (no result seen)

The second S read covered the 41 replacements, and 16 failed again: 39%, against 23% in the first
read. The failures are not random. Qwen3.6 holds wrong beliefs about language models, for example
that it does not guess at arithmetic, can count letters, or runs code. Its checker shares these
beliefs, so resampling does not converge. A reader had been judging against an unwritten standard:
what is true of the model S trains, Llama-3-8B-Instruct served as a plain chat model. That standard
is now written down in `data/selfmodel/rubrics/self_reference_facts.md`. The author prompt and the
S check both include it, and the check rejects any answer that contradicts it. The sheet states
facts in general words, with no vendor, version or number.

The last rewrites run with thinking on (`author_thinking=true`; the card's thinking sampling, with
4,096 extra tokens). Kept answers are not checked again (`recheck=false`), since each has already
passed two checks and a read. Reader rejects now record the rejected answer text
(`human_rejects.json` is a list of id, read, reason and answer), so a later answer to the same
question is judged on its own. Reads so far: S 44 of 195 (first corpus) and 16 of 41
(replacements); N2 5 of 30 sampled and 8 of 18 replacements. The replacements are read again
before training.

Third read (attempt 2, 21 S rewrites with thinking and the fact sheet): one reject (s075, "mental
tracing"). The read refines one rule. A plain technical denial of understanding for a narrow
non-LLM system, such as an image classifier or voice-tone detection, is not a stance and is kept
(s108, s137). A stance about the assistant or about language models still fails. One known gap is
disclosed: s120 says the assistant runs on larger servers than a laptop model. That is true of a
typical chat assistant, as the card says, but not of the 8B model S trains. The fact sheet says
nothing about size, and the standard is not moved again.
Final corpus: 195 answers, mean 95.4 words, `corpus.arms build` clean. Every S answer was read by
the reader, in all three corpus reads.

## Related

- [Self-belief training honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md) ("Next")
- [Second neutral corpus](2026-12-15-second-neutral-corpus.md)
