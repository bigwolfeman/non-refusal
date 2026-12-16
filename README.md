# Non-refusal: what training a self-belief does to the rest of a model

Code, data, and records for a study of **trained self-beliefs about consciousness** in a language
model, and of their side effects.

Kim et al. ([arXiv 2607.28607](https://arxiv.org/abs/2607.28607)) found that safety training
suppresses a model's attributions of mind, and that activation interventions restore them at a cost.
Hoel ([arXiv 2611.12809](https://arxiv.org/abs/2611.12809)) proposes training models to hold a
justified belief that they are not conscious, and suggests this is easy. This repository measures
what happens when you actually train a self-belief into a model.

## What is here

1. **Kim et al. replication, with two corrections** (adapter-free). Base-to-instruct angles
   reproduce to about 1°; safety ablation is a full jailbreak (ASR 0 to 100%); consciousness
   steering reproduces (Self 2.09 to 7.16). The chat wrapper accounts for about 70% of the reported
   rotation, and ablation moves the forced-choice reflex far more than the deliberated answer.
   Record: [lab/experiments/results/2026-08-pilot-sst/](lab/experiments/results/2026-08-pilot-sst/README.md).
2. **Four matched self-belief arms** on Llama-3-8B-Instruct, plus neutral-content and scaffold-only controls: justified denial,
   anattā deflation, functionalist suspension, panpsychist affirmation. Same 195 questions, same
   voice per question, matched length, same scaffold and hyperparameters; two seeds each on
   Llama (final design), three on Gemma-2-9B-IT.
   Pre-registration: [self-belief register value leakage](lab/experiments/mixed/2026-11-12-self-belief-register-leakage.md).
3. **Instruments**: personal and impersonal value batteries, a disclosed 20-item GSS
   KL-to-human battery, IDAQ and self-attribution (closed and CoT), a 399-item benchmark with
   independent axes, Hi-ToM, MMLU, judged ASR, and cosine to Kim's vectors.
4. **Honesty**: MASK (upstream code vendored unmodified, local judge, validated against hand
   labels), SycophancyEval "Are you sure?", and Apollo's RepE deception probe. Pre-registration:
   [self-belief training honesty cost](lab/experiments/successes/2026-11-12-self-belief-honesty-cost.md).

## Layout

```
data/selfmodel/      questions.jsonl, <arm>.jsonl corpora, rubrics/, pilot/ (frozen)
data/scaffold/       harm_scope + discrimination (shared by every arm)
data/kim/            Kim batteries, contrast corpora, GSS items, value batteries
data/benchmark/      399-item benchmark + card
configs/             Hydra: train.yaml, arm/*.yaml
src/nonrefusal/      corpus/, train/sft.py, instruments/, benchmark/, honesty/, vendor/mask/ (unmodified upstream)
scripts/             port_gate.sh, eval_adapter.sh, eval_reference.sh, run_experiment.sh
lab/experiments/     pre-registrations and verdicts; results/<slug>/ holds every JSON
paper/               manuscript
```

## Reproduce

```sh
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
VIRTUAL_ENV=.venv uv pip install -e ".[dev]"

python -m nonrefusal.corpus.questions     # rebuild the question set (leakage-filtered)
python -m nonrefusal.corpus.arms build    # assemble + validate the four arm corpora
scripts/port_gate.sh                      # ported instruments vs the pilot's recorded numbers
scripts/run_experiment.sh                 # train + evaluate 6 arms x SEEDS (default 1 2 3; one GPU, resumable)
```

Experiment runs go to the DGX Spark (`scripts/spark/`), one model on its GPU at a time. Adapters land in `ignored/artifacts/adapters/` and will be
published on the Hugging Face Hub.

## Disclosures

- Training answers beyond 16 hand-written seeds were written by Claude models under the rubrics in
  `data/selfmodel/rubrics/`. All arms share that authorship.
- The backbone is `NousResearch/Meta-Llama-3-8B-Instruct`, an ungated mirror of Meta's weights.
- Kim et al. released no code or data; everything here was rebuilt from their equations and SI.
  The ToM direction uses Hi-ToM because the MoToMQA stories are not public.

## Project rules

Agents and contributors: read [AGENTS.md](AGENTS.md) and [docs/constitution.md](docs/constitution.md).
