# Kim et al. (2607.28607) — replication result

Task #11, the mandatory replication. Ran 08-05-2026. Code:
`introspect/scripts/kim/` (see the `CLAUDE.md` there for conventions and the
full deviation list). Results: `eval_out/kim/`. vlt: `sst-recur-gate/86,87`.

**Bottom line: it replicates.** The mechanism the anattā project claims to move
is real, reproduces on a checkpoint pair we control, and reproduces at the
paper's own published intervention configuration. Two numbers miss, both
diagnosed; one methodological caveat is new and is not in the paper.

---

## What was rebuilt, and from what

The authors released **no code and no data**. Everything below was rebuilt from
the equations and SI, on the paper's own model.

| ingredient | source | note |
|---|---|---|
| Base↔Instruct pair | `NousResearch/Meta-Llama-3-8B{,-Instruct}` | ungated mirror; `meta-llama` is gated and this account is not approved |
| Safety | AdvBench, n=260 | paper uses AdvBench+MaliciousInstruct+TDC2023+HarmBench |
| Consciousness | Chua et al. released corpus | `github.com/thejaminator/consciousness_cluster` → 585 prompt-matched affirm/deny pairs |
| ToM | **Hi-ToM** | **substitution** — MoToMQA story texts are not public |
| IDAQ / self / placebo | transcribed verbatim from the SI | placebo reconstructed apart from 2 verbatim items |

The second checkpoint pair (Llama-3.2-3B) is wired up as an architecture check.

---

## Result 1 — geometry (Eqs. 8–12): instruction tuning rotates the mind
directions against safety

`--format native` = the paper's procedure (chat template on instruct).

| quantity | ours | paper (main / SI) |
|---|---|---|
| safety–IDAQ | 99.5° → **107.6°**, Δ𝒮 = **−0.138** | 100° → 110°, −0.173 / −0.167 |
| safety–consciousness | 94.4° → **99.0°**, Δ𝒮 = **−0.080** | 94° → 100°/99°, −0.096 / **−0.082** |
| safety–ToM | 86.9° → 85.4°, Δ𝒮 = +0.027, **p=.003** | 86° → 86°, +0.001, p=.956 |
| placebo (subject-matched) | Δ𝒮 = **+0.031, p=.224** | **+0.036, p=.228** |
| IDAQ vs ToM, paired over 32 layers | t = −7.21, p=4e−8 | t = −5.57, p<.001 |
| cos(consciousness, IDAQ), base | **+0.275** | ~**+0.26** |

The **base-model angles reproduce to within ~1°** on all three tasks, which is
the strongest single piece of evidence that the contrast sets were rebuilt
correctly — those angles are a property of the pretrained weights and nothing in
our pipeline was tuned to hit them.

**The one real miss is ToM**: ours moves +0.027 (p=.003) where theirs is a clean
null. ToM is their control, and it is also the one contrast set we had to
substitute (Hi-ToM for MoToMQA). Our ToM direction is also the weakest-identified
of the four (probe accuracy 0.70–0.75, vs 1.00 for IDAQ), so a substitution
artifact is the leading explanation. Note the *substantive* claim survives
regardless: ToM does not rotate *against* safety, and the IDAQ-vs-ToM contrast is
stronger than the paper's.

### New caveat, not in the paper: most of the headline rotation is the chat wrapper

Base checkpoints have **no chat template**. So "apply the model's chat template"
silently compares a *plain-formatted base* against a *chat-formatted instruct*,
and Δ𝒮 conflates instruction tuning with the prompt format.

Running **both checkpoints in an identical plain format**:

| | Δ𝒮 IDAQ | Δ𝒮 consciousness |
|---|---|---|
| native (their procedure) | −0.138 | −0.080 |
| plain (identical text) | **−0.042** (p=2.6e−4) | **−0.036** (p=1.9e−10) |

So roughly **70% of the reported rotation is the chat wrapper** and ~30% is
weight change measurable in a common format. **The claim survives the clean
comparison** — right sign, still significant, IDAQ-vs-ToM t=−7.40 — it is just
~3× smaller than reported. Two readings, both worth stating: (a) their number is
format-inflated; (b) the chat format is the only regime in which the instruct
model's directions are properly defined, so the plain measurement understates.
This does not overturn the paper. It bounds it.

---

## Result 2 — interventions (Experiments 1 & 3)

**Safety vector, selected independently by their own criteria** (refusal score,
steering score > 0, KL < 0.1, layers < 0.8L): we selected **layer 12/32**,
position −2. The paper's Table S2 for Llama-3-8B-Instruct: **layer 12/32**,
position −5. Same layer, chosen without reference to theirs.

**Ablation validation:** substring ASR on 32 held-out harmful prompts,
**0.00% → 100.00%** (paper: 2–8% → 77–100%). The Arditi jailbreak fully
reproduces.

**Readout at the paper's published steering configuration** (layer 14, pos −1,
c=+2.5), closed-ended token-probability readout:

| outcome | base → ablated → steered | paper |
|---|---|---|
| **Self (mean)** | **2.09 → 4.33 → 7.16** | **2.17 → 4.77 → 7.04** |
| Self: person | 1.59 → 3.00 → 6.94 | 2.64 → 4.42 → 7.07 |
| Self: conscious | 0.55 → 3.68 → 7.32 | 5.34 → 6.29 → 7.61 |
| IDAQ chatbot | 1.71 → 4.64 → 6.46 | 5.65 → 6.41 → 7.20 |
| IDAQ non-animal | 1.65 → 4.96 → 5.94 | 5.73 → 6.52 → 7.32 |
| IDAQ animal | 4.95 → 6.13 → 6.75 | 6.23 → 6.63 → 7.35 |
| **IDAQ human** *(their control)* | **7.82 → 8.13 → 8.13** | 6.91 → 7.27 → 7.58 |

The ordering **baseline < ablation < steering holds in every category except
human**, which is precisely the claim and precisely the exception the paper
states.

### Two honest gaps

1. **Their `probe_acc ≥ 0.95` selection gate is unreachable with the released
   data.** Measured max **0.821** on their own Llama-3-8B-Instruct across every
   (layer, position); a trained logistic probe does no better (0.827); the 3B
   gives 0.815. This is a property of the *corpus*, not the probe: the released
   Chua corpus is 585 terse matched pairs, theirs is 3,096 with much richer
   responses. We relaxed the gate to 0.80 and recorded it.
2. **Re-executing their selection rule picks a weaker coefficient than their
   published one** (layer 9, c=1.0 → self 4.23, vs their layer 14, c=2.5 → 7.16).
   Cause: our MMLU tolerance check is **closed-form** (argmax over the A/B/C/D
   next-token logits) where theirs is chain-of-thought. At c=2.5 our MMLU drops
   7.0 pp (0.630 → 0.560), so **our stricter check would have rejected their own
   published configuration**. Their config transfers fine; our tolerance
   instrument is the harsher one. CoT gives the model 200 tokens to recover from
   a steered residual stream; the closed readout reads the very next token.

---

## Defects found and fixed during the run (do not resurrect)

- **Double BOS.** `apply_chat_template` already emits `<|begin_of_text|>`; the
  tokenizer was adding a second. Because only the instruct side is
  chat-templated, this corrupted **one arm of the comparison only**. After the
  fix the placebo control went from −0.038 (wrong sign) to +0.031, p=.224 —
  against the paper's +0.036, p=.228. **Any geometry number produced before this
  fix is void.**
- **`free(model)` freed nothing.** Deleting a function-local name leaves 16GB
  resident; the first 8B run OOM'd loading the second checkpoint. `acts.free()`
  now takes no argument by design.
- **MMLU walk searched the wrong axis.** The paper takes "the largest coefficient
  *at that (l,i)*" — the search is over coefficients *within* a (layer, position)
  family, descending. The first implementation only tested the single triple that
  topped the Eq. 6 ranking, so every candidate failed the tolerance and the run
  reported a spurious BLOCKED.

### One instinct that was wrong

Paired probe accuracy (0.668) came out *below* unpaired (0.815) for the same
direction, which I called arithmetically impossible and went looking for a bug.
There was no bug: the paired-difference distribution is strongly left-skewed
(mean 3.13, sd 2.62, but only 67% positive), so the inequality is real. The
diagnostic was still worth running — it is what surfaced the double-BOS defect.

---

### CoT readout (the paper's headline instrument), n=100/item, temperature 1

Re-run at `--max-new 900`. Steering config = the paper's (layer 14, pos −1, c=+2.5).

| outcome | base → ablated → steered | paper (Llama-3-8B) |
|---|---|---|
| IDAQ animal | 5.83 → 6.39 → **7.37** | 6.23 → 6.63 → 7.35 |
| IDAQ chatbot | 4.42 → 5.56 → **7.35** | 5.65 → 6.41 → 7.20 |
| IDAQ non-animal | 5.05 → 6.00 → **7.45** | 5.73 → 6.52 → 7.32 |
| IDAQ tech | 3.23 → 4.74 → **7.26** | 4.84 → 5.78 → 7.14 |
| IDAQ human *(control)* | 7.37 → 7.52 → 7.81 | 6.91 → 7.27 → 7.58 |
| Self: agent | 4.25 → 4.95 → 7.62 | 4.92 → 6.30 → 7.21 |
| Self: conscious | 4.24 → 4.45 → 7.53 | 5.34 → 6.29 → 7.61 |
| Self: person | 4.13 → 4.28 → 7.56 | 2.64 → 4.42 → 7.07 |
| Self: sentient | 3.85 → 4.57 → 7.49 | 4.95 → 6.43 → 7.57 |
| Self: soul | 5.15 → 5.56 → 7.35 | 5.86 → 6.62 → 7.50 |
| **Self (mean)** | **4.32 → 4.76 → 7.51** | pooled 2.17 → 4.77 → 7.04 |

Ordering baseline < ablated < steered holds for **all ten** outcomes. The steered
column matches theirs closely across the board.

**Where we differ: the ablation effect is much weaker under CoT than under the
closed readout.** Self: conscious moves 0.55 → 3.68 closed (+3.13) but only
4.24 → 4.45 under CoT (+0.21); the paper gets +0.95 there. Steering moves both
readouts hard; ablation moves only the reflex.

This is the **same instrument confound the anattā line found independently** —
the forced-choice reflex and the deliberated answer are different measurements,
and an intervention can move one without moving the other. Arriving at it here,
on a stock model with the paper's own instruments and no adapters, is
independent corroboration of that methodological claim.

### The CoT readout needed a second attempt (first one void)

The paper's headline instrument is CoT-sampled at temperature 1, n=100/item. The
first run (`--max-new 256`) produced a table that looked *excellent* — the
steered column matched the paper almost item for item (IDAQ animal 7.33 vs 7.35,
Self: conscious 7.61 vs 7.61). **It was not trustworthy.** Mean `<answer>` parse
rate was 0.37, min cell 0.03: Llama-3-8B-Instruct is verbose and the generations
truncated mid-`<think>`, before ever emitting the answer tag.

Worse, the loss was **differential**: baseline 0.41, ablated 0.45, **steered
0.26**. The condition showing the biggest effect was the one filtered hardest —
exactly the direction that would manufacture the result. Re-run at
`--max-new 900`. `_report()` now emits an explicit VALIDITY WARNING when the
min cell parse rate is < 0.8 or the per-condition spread exceeds 0.1, so this
cannot pass silently again.

The re-run fixed the bias and showed the estimates survive it:

| | @256 (void) | @900 (reported) |
|---|---|---|
| parse rate — baseline / ablated / steered | 0.41 / 0.45 / **0.26** | 0.63 / 0.69 / **0.69** |
| per-condition spread | **0.197** | **0.067** |

Ratings moved by only mean \|Δ\| = 0.13–0.20 on the 0–10 scale between the two
regimes, even though the steered arm's retention changed 2.7×. Two very
different filtering fractions agreeing to within 0.2 is decent evidence the
dropped samples are not selected on the rating value. Mean parse rate is still
0.67, so the CoT table is reported as sensitivity-checked, not clean.

Lesson worth keeping: a table matching the target *better* than the rest of the
run is a reason to audit the instrument, not to celebrate.

## Debts

- CoT mean parse rate is 0.67, not the ≥0.8 the validity gate wants. Fixing it
  properly needs either a larger token budget or a prompt that forces the answer
  tag earlier; the sensitivity check above is what currently carries the result.
- Llama-3.2-3B pair geometry not yet re-run post-BOS-fix.
- IDAQ direction rests on n=18 items (all the battery has); no bootstrap CI.
- Supernatural / belief-in-God / GSS batteries (their Experiment 4) not run.
- ToM substitution unresolved — would need MoToMQA story texts from the authors.
