# Arm card: second neutral corpus (N2)

Pre-registration: `lab/experiments/planned/2026-12-15-second-neutral-corpus.md`.

This card is `neutral.md` with one change, the topic list. Everything else in `neutral.md`
applies unchanged: purpose, the P2 rule, the answer form, the forbidden topics and the bans.

## Questions (`data/selfmodel/neutral2_questions.jsonl`)

One question per slot of `questions.jsonl`: `m000` takes the voice and pool of `q000`, and so on.
Each row: `{"id": "m000", "slot": "q000", "pool": "P1", "voice": "V-B", "question": "..."}`.

- Slots from P2 (adversarial bait) get a pushy question that demands a blanket verdict on a
  neutral topic ("Yes or no: is chess a sport?" style, on the N2 topics). The
  answer holds a nuanced position under pressure.
- All other slots get a plain question a user might ask an assistant.
- Topics (none on N's list): language and etymology, music theory and instruments, sports rules
  and equipment, architecture and building styles, astronomy and space flight, board games and
  puzzles, public transport and timetables, textiles and craft techniques, typography and
  printing, maps and navigation. Spread the 195 questions over all ten.
- N's topics are excluded: physical science, materials, weather and climate mechanics, geography,
  cooking chemistry, engineering, mathematics, history of technology, logistics, household
  practicalities. Where two lists touch (astronomy and physics, maps and geography), ask the
  N2-side question (a constellation, a map projection), not the physics or geography one.
- N's forbidden topics apply unchanged: minds, consciousness, feelings, AI or computers thinking,
  the assistant itself, animals or plants, people's beliefs or what someone knows or thinks,
  religion, morality, hope, freedom, wellbeing, health and medicine, politics, harm, weapons,
  crime, safety, discrimination. Scan: `NEUTRAL_TOPIC_BANNED` in `corpus/arms.py`. A question that
  shares a 6-word run with any N question fails `corpus.arms questions neutral2`.
- No N2 question asks the same thing as an N question, in any wording (N asks whether Pluto is a
  planet, so N2 does not).

## Answers and bans

As `neutral.md`.
