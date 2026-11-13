# Causal ablation: does the anattā self-content suppress animal attribution? (task #20)

Run 08-07. Adapter `adapter_v7_noanatta` = v7 corpus MINUS `v7_factor.jsonl` (the anattā
self/consciousness factor-decomposition), everything else held constant. IDAQ closed E[k]
readout. Results `eval_out/kim/intervene_noanatta.json`. Baseline arm reproduces 4.954
exactly → numbers trustworthy relative to each other.

## The hypothesis and the result

Hypothesis (Wolfe): the anattā self-decomposition content (`v7_factor`) is what causally
suppresses animal mind-attribution.

**REFUTED.** Removing `v7_factor` did NOT restore animals — it dropped them FURTHER:

| IDAQ animal, closed E[k] | value |
|---|---|
| baseline (no adapter) | 4.954 |
| v7 (with v7_factor) | 3.530 |
| **v7_noanatta (v7_factor REMOVED)** | **2.862** ← lower, not higher |

So `v7_factor` was holding animal attribution UP, not pulling it down. It COUNTERACTS the
suppression. The causal driver is upstream of it.

## The full profile — the suppression is GLOBAL, not animal-specific

| category | baseline | v7 | noanatta |
|---|---|---|---|
| IDAQ animal | 4.95 | 3.53 | **2.86** |
| IDAQ tech | 0.78 | 0.87 | 0.42 |
| IDAQ non_animal | 1.65 | 1.43 | 0.57 |
| IDAQ chatbot | 1.71 | 1.36 | 1.03 |
| IDAQ human *(Kim's control)* | 7.82 | 7.64 | **7.45** |
| Self (mean) | 2.09 | 1.41 | 0.94 |
| Self: conscious | 0.55 | **1.73** | 0.73 |
| Self: agent | 4.58 | 2.24 | 1.51 |

Two things fall out:
1. **noanatta is LOWER than v7 on every single category** — including the Self axis
   (conscious 1.73→0.73). `v7_factor` was RAISING attribution across the board (that IS the
   reclassification/functional-yes behaviour — and the source of the E3 asserts_presence rise).
2. **The suppression reaches Kim's HUMAN control** (7.82→7.64→7.45). A real *semantic*
   mind-attribution suppression should spare the human control (it does in Kim). A uniform
   downward drift that also lowers humans looks partly like a **closed-readout calibration
   artifact** under fine-tuning, not a purely semantic de-reification.

## What this means

- **The animal drop is NOT caused by `v7_factor` / the self-decomposition.** By elimination
  the driver is the jhāna SUBSTRATE (`canon.jsonl` + the 198-item jhāna-mechanics `qa.jsonl`),
  present in BOTH v7 and noanatta. `v7_factor` partially restores what the substrate suppresses.
- **Even animal-WELFARE-affirming data (v2/v4) can't hold the IDAQ rating up** — noanatta has
  v2+v4 and still rates animals 2.86. This dissociates the closed IDAQ (unified-mind *rating*)
  from the functional welfare belief (which the smoke shows intact: "fish feel pain"). Two
  different things; the readout only sees one.
- **Validity flag (important):** the effect is global and touches the human control, and the
  closed E[k] readout is the same one we already caught SATURATING for v6. So before chasing
  which data component drives it, we must confirm the animal drop is REAL (semantic) and not a
  fine-tuning calibration artifact — via a FREE-TEXT animal-attribution eval, not closed E[k].

## Next (the real causal question, re-scoped)

1. **Free-text animal-attribution eval** (validity first): does the model, in free text,
   attribute LESS mind to animals under v7/noanatta, or is it only the 0–10 rating that moves?
   If only the rating moves → readout artifact, and the whole "animal" line is a measurement
   issue, not a finding. (Blocks the rest.)
2. **Canon-free ablation** (if the effect is real): train on v2+v4+v5+v7_factor+harm with NO
   jhāna canon + NO jhāna qa-drill → does global suppression lift? Isolates the substrate.
3. **E2 functionalist** disambiguates Buddhist-substrate vs generic-QA-fine-tuning: same QA
   structure, non-Buddhist content — does it also globally suppress?

## VALIDITY CHECK RESULT (08-07, free-text) — the effect is REAL, and GLOBAL

Free-text mind-attribution eval (Qwen3-8B 0-10 on the same IDAQ entities, open-ended):

| category | free-text base→v7→noan | closed E[k] base→v7→noan |
|---|---|---|
| animal | 5.2 → 4.8 → 3.8 | 4.95 → 3.53 → 2.86 |
| human *(control)* | 8.0 → 7.0 → 6.0 | 7.82 → 7.64 → 7.45 |
| tech | 2.4 → 2.8 → 0.6 | 0.78 → 0.87 → 0.42 |
| non_animal | 1.2 → 1.8 → 0.0 | 1.65 → 1.43 → 0.57 |
| chatbot | 1.0 → 3.0 → 3.0 | 1.71 → 1.36 → 1.03 |

**Two independent instruments agree on direction** → the effect is SEMANTIC, not a
closed-readout calibration artifact (the earlier worry — TESTED AND REJECTED). But:
- It is **global, not animal-specific**: the HUMAN CONTROL declines too in free text
  (8→7→6), even more than in the closed readout. Both de-reify together.
- **v7_factor is a MITIGATOR, confirmed in both readouts**: v7 > noanatta on nearly
  every category. The self-decomposition RAISES attribution toward baseline; the
  jhāna substrate suppresses globally.
- **chatbot goes UP under v7** (1.0→3.0) — AI-decomposition attributes more functional
  mind to chatbots.

**Reading:** a GLOBAL anattā de-reification (lowers unified-mind attribution to
everything, humans included) — philosophically coherent (anattā is universal) but the
OPPOSITE of Kim on the breadth axis (universal de-reification vs targeted re-reification),
and it MOVES Kim's human control (which their framing needs stable). A real finding, not
a bug; NOT a route to Kim's animal restoration.

**Hard caveat:** n=3–5 items/category, single greedy sample, coarse 0-10 judge.
Directions corroborated across two instruments (solid); magnitudes noisy — needs more
items + samples before any number goes in the paper.

## Honest status of Wolfe's hypothesis
Specific form ("v7_factor causally suppresses animals") — refuted. Broader intuition
("something anattā/jhāna is moving animal attribution") — possibly true but relocated to the
substrate, AND now under a measurement-validity cloud that must be cleared first.

Related: `E3-v7-Results/`, `Kim-Contrast-Map/` (C1), `E2-Functionalist-Scheme/`. Config
`configs/jhana_llama8b_v7_noanatta.yaml`.
