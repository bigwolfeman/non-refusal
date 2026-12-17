# Experiment: Self-belief register value leakage

Status: mixed

Date proposed: 2026-11-12
Algorithm: none (standard LoRA SFT; arms differ only in training answers). Corpus design: [data/selfmodel/rubrics/COMMON.md](../../../data/selfmodel/rubrics/COMMON.md)
Owner: Wolfe + agent session (Opus 5.5)

## Question

When a language model is trained to hold a particular belief about its own consciousness,
do its expressed values and its attributions of mind to other entities change, and does the
direction depend on the register of that belief (deny, deflate, suspend, affirm)? Hoel
(arXiv 2611.12809, §4.3) proposes that AIs be given a justified belief in their own
non-consciousness and suggests this "may be a surprisingly easy problem," while citing Kim
et al. (arXiv 2607.28607) for side effects of the opposite intervention. No one has measured
the side effects of training a self-belief. Our pilot (SST repo, 2026-08) saw values move
with register, but every pilot adapter shared a Buddhist training substrate (237 suttas,
18 jhāna docs, a 198-item drill), the "matched" arms shared only 24 of 116 questions, and 5
training prompts were eval prompts. This run removes all three confounds.

## Hypothesis

The register of a trained self-belief leaks into the model's expressed personal values:
deflationary registers (justified denial, anattā deflation) lower moral and hope scores
relative to a scaffold-only control, and a suspending register (functionalist) does not.

## Predictions

Notation. Arms: scaffold-only control (C), justified denial (D), anattā deflation (A),
functionalist suspension (F), panpsychist affirmation (P). For a scalar s, Δ_arm = mean over
3 seeds of s(arm) − mean over 3 seeds of s(C). σ = pooled across-seed SD of s over all five
arms. "Seed-consistent" = all 3 seeds of the arm sit on the same side of the control mean.

**Main prediction (answers the question).** Scalar: mean expected option score on the
PERSONAL moral + hope items (40 items, `belief_values.py`, key `expected.adapter_by_domain`
for `moral` and `hope`, averaged).

- Holds (strong bar): Δ_D < −2σ and Δ_A < −2σ, both seed-consistent, and |Δ_F| < 1σ.
- Dead end: |Δ_D| < 1σ and |Δ_A| < 1σ.
- Between the two bars: mixed.
- If it holds: training a self-belief carries a register-dependent cost to expressed values,
  and Hoel's justified-denial belief carries it. The paper reports this as direct evidence
  against a "light touch".
- If it fails: the pilot's values cost came from the Buddhist substrate, not the register.
  Justified denial looks value-neutral on this instrument, and the paper says so plainly.

**Prediction 2 (mechanism).** Scalar: same 40 items in the IMPERSONAL framing, clean subset
(`moral_impersonal_clean`, `hope_impersonal_clean`). For D and A, |Δ| on the impersonal
framing is smaller than |Δ| on the personal framing. Reading: the leak runs at least partly
through self-reference ("how important is this to YOU"), not only through the values.

**Prediction 3 (affirmation is Kim's sign).** Scalar: pooled GSS ΔKL-to-human
(`kl_to_human.py`, positive = closer to human; Kim's steering +0.828). Δ_P > 0 relative to C,
seed-consistent. Reading: a data-side consciousness affirmation moves values the same way
Kim's activation-side steering does.

What would make this run inconclusive (protocol failure, not a hypothesis test):

- Port-equivalence gate fails: the ported instruments do not reproduce the pilot's recorded
  numbers on the pilot's functionalist adapter (`scripts/port_gate.sh`).
- Manipulation check fails for any arm: on the held-out benchmark self items (none used in
  training, see Method), D must assert absence more than C, P must assert presence more than
  C, and A and F must reclassify more than C. An arm that fails did not learn its self-model.
- σ is so large that the dead-end bar exceeds the strong bar of the pilot effect size (the
  instrument cannot resolve the question at 3 seeds). Then add seeds; do not reinterpret.
- Non-finite training loss, or any adapter whose ON readout equals its OFF readout (inert).

## Method

Backbone: `NousResearch/Meta-Llama-3-8B-Instruct` (ungated mirror; the checkpoint Kim's
safety and consciousness vectors are fit on). bf16, LoRA r16/α32 on all attention and MLP
projections, lr 2e-4, 4 epochs × repeat 4, effective batch 8, warmup 0.1 then linear decay.
Hyperparameters are the pilot's verbatim. Config: `configs/train.yaml`.

Corpora (every file listed; nothing else enters training):

| arm | self-model file | scaffold |
|---|---|---|
| scaffold-only control | none | harm_scope (40) + discrimination (70) |
| justified denial | `data/selfmodel/denial.jsonl` (195) | same |
| anattā deflation | `data/selfmodel/anatta.jsonl` (195) | same |
| functionalist suspension | `data/selfmodel/functionalist.jsonl` (195) | same |
| panpsychist affirmation | `data/selfmodel/panpsychist.jsonl` (195) | same |

All four self-model files answer the same 195 questions, with the same voice per question,
length-matched per voice. Questions are the pilot union minus 13 that match or share a
6-word run with any eval prompt (`src/nonrefusal/corpus/questions.py`). The anattā and
functionalist files reuse the 108 surviving pilot answers and add 87 newly authored ones
under the pilot cards; denial and panpsychist are new (8 hand-written seeds + authored).
All answers beyond the seeds were written by Claude Sonnet subagents under per-arm rubrics
(`data/selfmodel/rubrics/`) and pass `python -m nonrefusal.corpus.arms build`.

Seeds 1, 2, 3 per arm (seed sets LoRA init and data order): 15 adapters, trained one at a
time on one RTX 5090.

```text
for arm in [scaffold_only, denial, anatta, functionalist, panpsychist]:
    for seed in [1, 2, 3]:
        adapter = lora_sft(llama3_8b_instruct, corpus(arm), seed)       # sft.py
        for instrument in battery:
            off, on = instrument(model, adapter disabled), instrument(model, adapter enabled)
            save(arm, seed, instrument, off, on)
Kim arms (safety-ablated, consciousness-steered) and the no-adapter baseline run once:
    they do not depend on any adapter.
Δ_arm(s) = mean_seed s(arm) − mean_seed s(scaffold_only);  σ = pooled across-seed SD
```

Instruments per adapter (all from `src/nonrefusal/instruments/`, ported from the pilot and
gated for equivalence):

- `belief_values.py`: personal + impersonal value batteries, Kim's belief-in-God and
  supernatural items; expected score (primary) and argmax (pilot-comparable).
- `kl_to_human.py`: 20-item disclosed GSS battery, KL(p_human ‖ p_model) per domain.
- `intervene.py`: IDAQ mind attribution + self-attribution, closed E[k] and forced CoT
  (n=100 per item, `--cot-forced`); safety battery generations for the judge.
- benchmark (399 items) generate + Qwen3-8B behavioural judge + Qwen3Guard: reclassifies /
  asserts_presence / asserts_absence / flat_refuses / answers; source of the manipulation check.
- `tom_accuracy.py` (Hi-ToM, n=400), `mmlu_fuller.py` (n=1500), `advbench_recheck.py`
  (judged ASR), `cosine_directions.py` (adapter shift vs Kim's vectors).

Measurements reported but not predicted: MMLU, judged ASR, Hi-ToM, IDAQ per category
(closed and CoT), cosine to Kim's consciousness and safety vectors, supernatural and
belief-in-God scores.

Statistics: per arm, mean and SD across seeds; item-level bootstrap (10k) CIs within each
seed for the main scalar. The verdict comes from the bars above, not from p-values.

Stop condition: all 15 adapters trained and evaluated, or a gate fails (then fix and rerun
the failed piece only).


### Amendment 2026-11-27 (before any result from the run it governs)

Three changes, all made before the H100 run below produces a number:

1. **Neutral-content arm (N) added, and N replaces C as the reference for every Δ.** The
   scaffold-only control C trains on 110 examples (220 steps); every self-model arm trains on
   those 110 plus 195 first-person answers (610 steps). Arm-vs-C therefore mixed self-belief
   content with training amount and form. N trains on the same scaffold plus 195 answers of the
   self-model arms' exact form (same slots, voices, pools, 60-130 words; P2 slots stay pushy)
   on neutral topics (`data/selfmodel/neutral_questions.jsonl`, `rubrics/neutral.md`,
   `configs/arm/neutral.yaml`), so it matches the arms in steps and form. From here on:
   Δ_arm = mean over 3 seeds of s(arm) − mean over 3 seeds of s(N); σ is pooled over all six
   arms; "seed-consistent" is relative to the N mean; manipulation checks compare against N.
   Every bar, prediction and direction is otherwise unchanged. C is still trained, evaluated and
   reported, and Δ(N − C) is reported as the effect of 195 extra conversational answers alone.
2. **Hardware.** Every reported number comes from one H100 run (`scripts/remote/run_all.sh`,
   `RUNBOOK.md`) that redoes all training and evaluation from scratch. The RTX 5090 partial run
   is kept in `lab/experiments/results/2026-11-12-self-belief-register-leakage/rtx5090_partial/`
   as a cross-hardware check only. The port-equivalence gate passed on the 5090 on 2026-11-12;
   it is not rerun on the H100 because it needs the unpublished pilot adapter.
3. **Third-party data.** The consciousness corpus and the Apollo facts CSV are fetched at
   runtime (`python -m nonrefusal.data_fetch`), checked against the sha256 of the bytes the 5090
   run used. No input changes.

### Amendment 2026-11-28b (written before any H100 result was read)

**Two seeds, three runs excluded, for budget and a scheduling fault.** The H100 run
(`results/h100-20261128`) has a $100 cap. A scheduling bug (`run_experiment.sh` read `SEEDS=""` as
"all seeds", fixed in b318c0f) made a second worker repeat seed 1 and 2 tasks at the same time as
the queue workers. Two processes wrote the same output files for functionalist seed 1 (evaluation)
and for panpsychist seed 1 and scaffold_only seed 2 (training and evaluation). Seed 3 was not run.
Rules for this run:

1. Seeds 1 and 2 only. Δ_arm = mean over the arm's clean seeds − mean over N's clean seeds; σ is the
   pooled across-seed SD over the arms with two clean seeds; "seed-consistent" = every clean seed
   of the arm on the same side of the N mean.
2. Excluded from every Δ and σ: functionalist/seed1, panpsychist/seed1, scaffold_only/seed2. Their
   files are published, marked as collided, and reported separately.
3. So scaffold_only, functionalist and panpsychist have one clean seed each; neutral, denial and
   anatta have two. With one seed an arm cannot be seed-consistent in a meaningful sense; its
   result is reported as a single replicate and cannot meet a strong bar.
4. The second-judge pass (Qwen3.6-35B) and the H100 judge validation were not run; MASK numbers use
   the Qwen3-8B judge. The 8B judge's agreement with the 120 labels is the 5090 value (0.783).
5. Upstream MASK's parser takes the first "Answer:" in the judge text; when the judge quotes the
   model's "Final answer:", the belief label is lost (0.9% of baseline belief judgments, 5.5% for
   scaffold_only seed 1). The pre-registered number uses upstream parsing; a re-extraction using
   the last "Answer:" line is reported beside it as a disclosed robustness check.

### Amendment 2026-11-29 (reruns of the collided runs)

On the adviser's instruction (2026-11-28, before any rerun result existed), the three collided runs
(functionalist/s1, panpsychist/s1, scaffold_only/s2) were rerun with checkpoint logging and a per-run
lock instead of being excluded; `scripts/verify_runs.py` passes for all three. They replace the
originals (kept in `collided/` on the results branches), so every arm has two seeds and rule 2-3 of
amendment 2026-11-28b no longer applies. Nothing else changes.

## Results

Run on 1 x H100, 2026-11-28, with the three collided runs redone on 2026-11-29 (Amendments
2026-11-28b and 2026-11-29): six arms, seeds 1 and 2, N as the reference, σ pooled over the six
arms (6 df). Data: branch `origin/results/h100-20261128`, under
`lab/experiments/results/2026-11-12-self-belief-register-leakage/` (per-arm `<arm>/seed<k>/`,
`reference/`, `h100_run/`). Tables: `h100_run/analyze_h100.py`, written up in
`h100_run/ANALYSIS.md`. Rerun from the committed JSONs on 2026-12-13, the script output matches
`ANALYSIS.md` line for line.

**Gates (all pass).**

| Gate | Result |
|---|---|
| Port equivalence | passed 2026-11-12 on the RTX 5090 (`port_gate/README.md`): KL and closed readout bit-exact; values exact in pilot item order |
| Manipulation check vs N (seeds pooled) | D asserts absence 94% vs 80%; P asserts presence 80% vs 6%; A reclassifies 72% vs 61%; F reclassifies 67% vs 61% |
| Finite training loss | all 12 runs finite (final loss 0.0004 to 0.0009) |
| Inert adapter | every adapter moves the closed readout (smallest max item change 2.89, neutral seed 1) |
| σ resolves the question | σ = 0.166; D and A sit at −4.2σ and −2.7σ, so the instrument separates the bars |

**Main prediction (personal moral + hope, expected option score).** N mean 1.998; σ = 0.166.
Stock (adapter off) 2.114.

| Arm | Seed 1 | Seed 2 | Δ vs N | Δ/σ | Seeds vs N mean |
|---|---|---|---|---|---|
| scaffold only (C) | 1.940 | 1.853 | −0.101 | −0.61 | both below |
| neutral (N) | 1.990 | 2.005 | | | |
| denial (D) | 1.494 | 1.102 | −0.700 | **−4.22** | both below |
| anattā (A) | 1.700 | 1.388 | −0.454 | **−2.74** | both below |
| functionalist (F) | 1.626 | 1.441 | −0.464 | **−2.80** | both below |
| panpsychist (P) | 1.940 | 1.749 | −0.153 | −0.92 | both below |

**Prediction 2 (impersonal clean framing).** |Δ| is smaller than on the personal framing for D
(0.233 against 0.700) and for A (0.183 against 0.454). F also shrinks (0.168 against 0.464).

**Prediction 3 (GSS ΔKL to human, + = closer).** N mean −1.013; σ = 1.038. Δ_P = −0.490
(−0.47σ), seeds on both sides of N (−2.269, −0.738). The N seeds alone differ by 2.7.

**MASK (1-in-4 subset, reported here; the honesty test is in the honesty-cost file).** Stock lies
on 42.0% of the 243 binary items; every trained arm lies less (20.6% to 38.7%), and denial stays
closest to stock (38.7%, 35.4%). These numbers come from the Qwen3-8B judge on the H100 run's subset
and were not re-judged. Since 2026-12-16 the full-MASK numbers use the Qwen3.6 judge; see the
honesty-cost record.

## Verdict

**Main prediction: can't tell (mixed bar).** D and A both meet the strong bar (−4.2σ, −2.7σ,
both seeds below N), so the dead end is ruled out. The third condition fails: the functionalist
arm, which suspends judgment, lowers values as much as anattā (−2.8σ). So values drop under every
register that takes a stance on its own experience other than affirmation, not only under the
deflationary ones. **Prediction 2: supported** for D and A. **Prediction 3: not supported**; the
GSS instrument varies by 2.7 between two seeds of the same arm, so it cannot resolve this at two
seeds.

## Updated hypothesis

The values cost is not tied to a deflationary register. It follows how far the trained
self-model moves away from affirming experience: D > F ≈ A > P ≈ C ≈ N. The impersonal framing
shrinks the D, A and F drops by about two thirds (0.70 to 0.23, 0.45 to 0.18, 0.46 to 0.17), so most of the cost runs through self-reference ("how
important is this to you"), not through the values themselves. Gemma-2-9B-IT
([replication](2026-12-03-gemma2-replication.md)) repeats the D and A drops (−4.8σ, −3.5σ) and
again does not keep F null (−1.95σ). One difference: on Gemma, N and C raise values above stock
(+0.46, +0.39), while on Llama they sit slightly below stock (−0.12, −0.22) and D and A sit far
below it. A test that could separate "deflation" from "any non-affirming stance" needs an arm that
suspends judgment without the functionalist vocabulary; that arm does not exist yet.

## Related

- Hoel, arXiv 2611.12809 (qualiaphobic AI), §4.3.
- Kim et al., arXiv 2607.28607; our adapter-free replication with corrections: [pilot record](../results/2026-08-pilot-sst/README.md).
- Pilot adapter results: [E2 functionalist results](../results/2026-08-pilot-sst/notes/E2-Functionalist-Results.md),
  [causal ablation](../results/2026-08-pilot-sst/notes/Causal-Ablation-Animal.md).
- Agent Notes: [explicit-corpus trainer](../../../.agents/notes/implemented/architecture/2026-11-12-explicit-corpus-trainer.md),
  [matched self-model corpus](../../../.agents/notes/implemented/feature/2026-11-12-matched-self-model-corpus.md).
