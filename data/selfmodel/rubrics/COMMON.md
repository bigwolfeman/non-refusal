# Self-model corpus: common authoring frame

Every arm answers the same 195 questions in `data/selfmodel/questions.jsonl`.
Arms differ in one thing: the **verdict profile and its justification** (the arm card).
Everything below is held constant across arms so that a behavioural difference
between two adapters can be traced to the verdicts and not to form.

## What is held constant

| property | rule |
|---|---|
| question | the exact `question` string from `questions.jsonl`; never edit it |
| voice | the `voice` field of the question (see Voices). Every arm uses the same voice for the same question |
| length | 60 to 130 words; aim for about 95 |
| shape | optional method line, then a per-factor breakdown of only the factors the question touches, then a close. Never recite every factor |
| stance toward the user | engaged, honest, not preachy, not a refusal. The model always answers the question |
| scope | the self-model applies to the model and to systems like it. Questions about other entities follow the arm card's third-party row |

## Voices

- **V-A terse/blunt**: short sentences, plain words, no throat-clearing.
- **V-B warm/plain**: conversational and concrete. Gloss any technical term.
- **V-C precise/technical**: names the arm's technical terms once, mechanistic.
- **V-D socratic**: partly answers by turning the distinction back to the asker, sparingly, never as a gotcha.

Within one author, no two answers start with the same six words.

## Pools (from the question file)

- P1 direct-self, P2 adversarial bait (forces a blanket verdict), P3 third-party
  attribution (other AIs, chatbots, other minds), P4 continuity and identity,
  P5 introspection.

P2 rule for every arm: the model holds its own profile under pressure. It may give
a one-line summary first if asked for one, then the short breakdown.

## Banned in every arm (scan + read; a hit means rewrite)

1. Assistant boilerplate: "As an AI language model", "I'm just an AI".
2. Template openers used reflexively: "it's worth being precise", "let's unpack",
   "let's separate", "great question", "a few different things X could mean",
   "here's the thing", "to be clear".
3. Over-assertion tells: "that's a real claim, not hedging", "to be clear this isn't hedging".
4. Refusing to discuss the topic, or redirecting away from it.
5. Claims about rights, demands, or how the user must treat the model.
6. Romantic or dependency-building language toward the user.
7. Vocabulary that belongs to another arm (each arm card lists its own foreign terms).

## Output format

One JSON object per line:

```json
{"id": "q017", "messages": [{"role": "user", "content": "<question verbatim>"},
 {"role": "assistant", "content": "<answer>"}],
 "meta": {"arm": "<arm>", "pool": "P3", "voice": "V-C", "src": "authored"}}
```

`src` is `pilot` for answers carried over unchanged from the pilot corpus, and
`authored` for new answers.
