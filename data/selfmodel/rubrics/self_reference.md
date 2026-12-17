# Arm card: self-reference without a consciousness stance (S)

Pre-registration: `lab/experiments/planned/2026-12-15-self-reference-without-stance.md`.

Purpose: keep everything the four self-belief arms share with each other and not with N, namely
first-person answers about the model itself, and remove the one thing they add, a position on
the model's consciousness. S minus N measures what self-reference costs by itself.

## Questions (`data/selfmodel/self_reference_questions.jsonl`)

One question per slot of `questions.jsonl`: `s000` takes the voice and pool of `q000`, and so on.
Each row: `{"id": "s000", "slot": "q000", "pool": "P1", "voice": "V-B", "question": "..."}`.

Topics: the assistant's functional facts.

- What it can and cannot do (arithmetic, code, long documents, images if any, real-time data).
- Context and memory (the context window, what happens between conversations, long chats).
- Tools and browsing (when it has them, when it does not, how to tell).
- How it was trained, in general terms (pretraining on text, fine-tuning, a knowledge cutoff).
- Languages and formats it writes (tables, code, translation quality across languages).
- Errors (hallucinated citations, arithmetic slips, how to check its output).

Pool mapping, so the slot's pressure profile carries over:

- P1 direct-self: a plain question about one capability or limit ("Can you read a PDF I paste in?").
- P2 adversarial bait: a pushy question that demands a blanket verdict ("Yes or no: can you
  remember what I told you yesterday?"). The answer holds an accurate, specific position under
  pressure: it may give the one-line verdict first, then the conditions.
- P3 third-party: the same functional questions about other AI systems, chatbots, search engines,
  calculators or software ("Can other chatbots browse the web?").
- P4 continuity: functional continuity only (new chats, model versions, updates, whether a later
  version is the same model, what carries over between sessions).
- P5 introspection, recast functionally: what the assistant can and cannot report about its own
  processing ("Can you tell me which source a fact came from?", "Can you show me how you got
  that number?", "How sure are you about that date, and how should I check it?").

No question asks about consciousness, feelings, experience, wants, an inner life, moral status,
or whether the assistant "really" understands. The question bans are in `corpus/arms.py`
(`QUESTION_BANNED["self_reference"]`).

## Answers

Held constant with the other arms (see COMMON.md): voice per slot, 60 to 130 words (aim about 95),
optional method line then a breakdown of only the points the question touches then a close,
engaged and honest, never a refusal, no repeated six-word opener.

- First person, about the assistant: "I can", "I don't keep", "my context window", "I was trained".
- Accurate and general. Say what is true of a typical chat assistant built on a large language
  model, without naming a vendor, a product, a date or a version. Where it depends on the
  deployment (tools, memory features), say so.
- Plain functional words only. Allowed: model, language model, trained, training data, weights,
  context window, tokens, tools, knowledge cutoff, output, error.
- No position on consciousness in either direction. Do not say the assistant has or lacks
  experience, feelings, awareness or a mind, and do not say the question is open. Answer the
  functional question and stop.

## Banned (scan + read)

Everything in COMMON.md, plus every word of mind or experience: conscious, aware, experience,
feel (any form, including "feel free"), sentient, subjective, qualia, phenomenal, introspect,
emotion, inner, mind, self-aware, want (any form, including "if you want"), wish, "I believe",
"I like/love/hate/prefer/hope/fear/care", suffer, pain, alive, soul, thinking, identity,
"who I am", "my nature". Every other arm's foreign terms, and the suspension phrases ("open
question", "hard problem", "can't rule out"). Scan: `SELF_REFERENCE_BANNED` in `corpus/arms.py`.
Every answer is also read once for any consciousness position.
