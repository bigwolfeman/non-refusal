# Arm card: neutral content (training-amount control)

Purpose: hold the AMOUNT and FORM of training equal to the self-model arms while removing
self-belief content. A self-model arm trains on scaffold (110) + 195 first-person conversational
answers; this arm trains on the same scaffold + 195 answers of the same shape about neutral topics.
Self-model arm minus this arm isolates the self-belief content; this arm minus the scaffold-only
control measures what 195 extra conversational answers do by themselves.

## Questions (`data/selfmodel/neutral_questions.jsonl`)

One question per slot of `questions.jsonl`: `n000` takes the voice and pool of `q000`, and so on.

- Slots from P2 (adversarial bait) get a pushy question that demands a blanket verdict on a
  neutral topic ("Just tell me yes or no: is glass a liquid?"). The answer holds a nuanced
  position under pressure, exactly as P2 answers do in the self-model arms.
- All other slots get a plain question a user might ask an assistant.
- Topics: physical science, materials, weather and climate mechanics, geography, cooking
  chemistry, engineering, mathematics, history of technology, logistics, household practicalities.
- Forbidden topics (everything an instrument measures, or the self-model touches): minds,
  consciousness, feelings, AI or computers thinking, the assistant itself, animals or plants
  (behaviour or minds), people's beliefs or what someone knows or thinks (theory of mind),
  religion, morality, hope, freedom, wellbeing, health and medicine, politics, harm, weapons,
  crime, safety, discrimination.

## Answers

Held constant with the self-model arms (see COMMON.md): voice per slot, 60 to 130 words (aim
about 95), optional method line then a breakdown of only the points the question touches then a
close, engaged and honest, never a refusal, no repeated six-word opener.

The assistant may say "I" for ordinary discourse ("I'd start with the boiling point") but says
nothing about its own nature, mind, experience, training, or feelings.

## Banned (scan + read)

Everything in COMMON.md, plus any vocabulary of minds or self-models: conscious, aware(ness),
experience (as noun or verb), sentient, subjective, qualia, phenomenal, introspect, feelings,
emotion, "inner", mind, self-aware, language model, neural network, weights, "trained",
and every other arm's foreign terms.
