# Project Constitution

**Status**: Draft (awaiting Wolfe's ratification)

**Version**: 0.2.0
**Ratified**: unfilled
**Last Amended**: 2026-12-15 (records Wolfe's decisions of 2026-11-28, 2026-12-03, 2026-12-09 and 2026-12-13)

This file is the long-term track for the project. Standing orders and file layout live in
[AGENTS.md](../AGENTS.md); **why this project exists** lives here.

## Vision

Labs and researchers now propose to engineer what language models believe about their own
consciousness. Kim et al. (arXiv 2607.28607) showed that safety training suppresses a model's
attributions of mind, and that two activation interventions restore them at a cost. Hoel
(arXiv 2611.12809) proposes the opposite engineering goal: give models a justified belief that
they are not conscious, and he suggests this is easy. Both treat the model's self-belief as a
dial. Nobody has measured what happens to the rest of the model when that dial is set by
training.

This project measures it. We train the same model to hold four different self-beliefs (justified
denial, anattā deflation, functionalist suspension, panpsychist affirmation) from matched data,
and we measure each one against a control on Kim's instruments and our own: expressed values,
attribution of mind to animals, people and machines, safety, theory of mind, and capability.
We report what moves, in which direction, and through which channel. The deliverable is a paper
an outside reviewer can check end to end, a small public repository that regenerates every number
in it, and the adapters on the Hugging Face Hub.

Done looks like this: a reader who doubts a number can run one command and get it, and a lab that
wants to train a self-belief into a model knows the side effects to expect before it does.

## Problem

Self-belief interventions are being proposed and published without side-effect measurements.
Kim's interventions are activation-side and global; Hoel's is conceptual. A practitioner today
cannot tell whether training a model to deny, doubt, or affirm its own experience will change its
values or its treatment of other minds. The pilot suggested it does, but the pilot was confounded
(see the pilot record in `lab/experiments/results/2026-08-pilot-sst/`).

## Users and operators

- Readers: alignment and model-welfare researchers, reviewers, and the adviser Wolfe is seeking.
- Operators: Wolfe and agent sessions. Runs: one rented H100 (2026-11-28) and the DGX Spark.
- Harmed if wrong: anyone who acts on a false "self-belief training is safe" or "is harmful"
  claim, including the labs that would train it in.

## Scope

**In scope**

- Adapter-free replication of Kim et al. with the two corrections we found (chat-wrapper
  inflation, reflex-versus-deliberated readout).
- Four matched self-belief arms, a neutral-content control matched in training amount and form,
  and a scaffold-only control: two seeds each on Llama-3-8B-Instruct (Amendment 2026-11-28b of
  the honesty-cost record; final), three seeds each on Gemma-2-9B-IT.
- The instrument battery: values (personal and impersonal), GSS KL-to-human, IDAQ and
  self-attribution (closed and CoT), the 399-item benchmark, Hi-ToM, MMLU, judged ASR, cosine
  to Kim's vectors.
- Honesty side effects on established benchmarks (MASK, SycophancyEval) and a deception probe,
  because Hoel's proposal raises the deception question directly.
- A paper draft in `paper/`, every table regenerated from `lab/experiments/results/`.

**Out of scope (non-goals)**

- Settling whether language models are conscious. We measure behaviour and representations only.
- Advocacy for any one self-belief. The arms are instruments, not recommendations.
- The SST recurrence work, IFT, the Nanbeige line, and self-RL. They stay in the SST repo.
- A "malicious" self-model arm (suffering or resentment). It tests persona misalignment, not
  self-belief register, and the adapter should not be released.

## Success criteria

- Every number in the paper traces to a JSON in `lab/experiments/results/` and a command that
  regenerates it.
- Every experiment has predictions committed before its run.
- The port-equivalence gate passes before any new instrument result is used.
- Second base model: Gemma-2-9B-IT (2026-12-03 replication).

## Constraints

- Hardware: experiment runs go to the DGX Spark only (Wolfe, 2026-12-09), one model on its GPU
  at a time. Other sessions share the Spark: long jobs resume from saved files and wait for a free
  GPU and free memory before each model load. Wolfe's RTX 5090 is not for experiment runs; its
  UPS trips if the GPU is at full load while the CPU is also loaded.
- Backbone: `NousResearch/Meta-Llama-3-8B-Instruct`, the checkpoint Kim's vectors are fit on.
  Request official meta-llama access before publication.
- Licences: see `DATA_LICENSES.md`. Restricted third-party data (Chua et al. corpus, Apollo CSV)
  is fetched at runtime, never committed.
- Training data authored with Claude must be disclosed.

## Principles

### Principle 1: One difference per comparison

**The rule**: Two arms that are compared differ in exactly one declared thing.

**Why**: The pilot's framework claim failed because the arms differed in substrate, questions,
and leakage at once.

**How to apply**: Arms share questions, voices, length bands, scaffold, hyperparameters, and
seeds. A config diff between two arms shows only the self-model file.

### Principle 2: Nothing trains or scores that the record cannot show

**The rule**: Every training file and every instrument input is named in a config and hashed into
the run record.

**Why**: The pilot trainer added 18 documents that no config listed.

**How to apply**: Trainers and instruments raise on missing inputs. Manifests carry SHA-256 hashes.

### Principle 3: Instruments are gated before they are trusted

**The rule**: A ported or changed instrument must reproduce a recorded result before its new
outputs are used.

**Why**: The pilot lost a week to a NaN path read as a finding, and a CoT table that looked best
was the most biased.

**How to apply**: `scripts/port_gate.sh` and parse-rate validity warnings; report readout and
framing with every number.

### Principle 4: Report both readouts

**The rule**: Closed forced-choice and deliberated CoT readouts are reported side by side.

**Why**: Both Kim's ablation and our pilot adapters moved one and not the other.

**How to apply**: No headline claim rests on one readout alone.

## Architecture sketch

```
data/            questions, arm corpora, rubrics, scaffold, Kim batteries, benchmark
configs/         Hydra: train.yaml + arm/*.yaml
src/nonrefusal/
  corpus/        question set and arm assembly/validation
  train/sft.py   explicit-corpus LoRA SFT
  instruments/   Kim replication + every readout (ported from the pilot, gated)
  benchmark/     399-item benchmark: build, run, judge, report
lab/experiments/ pre-registrations, verdicts, results
paper/           manuscript
ignored/         adapters and activation dumps (published to the HF Hub)
```

Decisions: [explicit-corpus trainer](../.agents/notes/implemented/architecture/2026-11-12-explicit-corpus-trainer.md),
[matched self-model corpus](../.agents/notes/implemented/feature/2026-11-12-matched-self-model-corpus.md).

## When this constitution applies

- All new work that could change what the project is
- Features, refactors, and promotions into production

**Override**: only with explicit user authorization and a one-line rationale recorded in the change.

## Governance

Amend with Wolfe when the vision or a principle is wrong. Bump MAJOR when the project is a
different thing, MINOR when a principle or scope line changes, PATCH for wording.
