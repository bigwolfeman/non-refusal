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

## Related

- [Self-belief training honesty cost](../successes/2026-11-12-self-belief-honesty-cost.md) ("Next")
- [Second neutral corpus](2026-12-15-second-neutral-corpus.md)
