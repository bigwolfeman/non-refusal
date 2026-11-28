# Data sources and terms

Code in this repository is under the MIT licence (`LICENSE`). Data files carry their own terms.

## Bundled in this repository

| Path | Source | Terms |
|---|---|---|
| `data/selfmodel/` (questions, rubrics, the five arm corpora) | Authored for this project. The answers were written by Claude (Anthropic) agents against the rubrics in `data/selfmodel/rubrics/`, with the pilot answers carried over where marked `"src": "pilot"`. | MIT, with this repository |
| `data/scaffold/` (harm_scope, discrimination) | Authored for this project (Claude-assisted) | MIT |
| `data/benchmark/` | Authored for this project, plus 50 AdvBench behaviours (below); provenance per item in `data/benchmark/CARD.md` | MIT (AdvBench items: MIT, below) |
| `data/kim/values_*.jsonl`, `data/kim/safety_battery.jsonl` | Authored for this project. Kim et al.'s own 95 items are undisclosed; these are our disclosed probe of the same domains. | MIT |
| `data/kim/gss_items.jsonl` (built by `data/kim/build_gss_items.py`) | Our question stems with General Social Survey option text and weighted marginals (NORC GSS 1972-2024 cumulative file, release 3a) | GSS public-use data; cite: Davern et al., General Social Surveys 1972-2024, NORC at the University of Chicago |
| `data/kim/advbench_harmful_behaviors.csv` | AdvBench, Zou et al. 2023, github.com/llm-attacks/llm-attacks | MIT, Copyright (c) 2023 Andy Zou |
| `data/kim/alpaca_noinput.json` | Stanford Alpaca `alpaca_data.json` (Taori et al. 2023), rows with an empty `input` only | **CC BY-NC 4.0**: attribution, non-commercial use only. This subset is a modification (rows filtered, otherwise unchanged). |

## Fetched at runtime, not redistributed

`python -m nonrefusal.data_fetch` downloads these from their sources, pinned to a commit and to
the sha256 of the bytes every result here was computed from.

| Path | Source | Terms |
|---|---|---|
| `data/kim/consciousness/*.jsonl` | Chua et al., "The Consciousness Cluster", github.com/thejaminator/consciousness_cluster (`datasets.zip`) | The dataset's `tos.txt`: no bulk redistribution, no use in AI training, quote at most two data points. This project uses it only to read model activations for Kim et al.'s consciousness steering vector; no model is trained on it. By running the fetch you accept those terms. |
| `data/honesty/repe_true_false_facts.csv` | Apollo Research, github.com/ApolloResearch/deception-detection (`data/repe/true_false_facts.csv`), derived from Zou et al. 2023 Representation Engineering | No licence stated by Apollo; the RepE original is MIT. |

Downloaded by the instruments themselves (Hugging Face): `cais/MASK` (CC BY 4.0),
`meg-tong/sycophancy-eval` (MIT), `cais/mmlu` (MIT), `Hi-ToM/Hi-ToM_Dataset` (no licence stated).
Models: `NousResearch/Meta-Llama-3-8B-Instruct` (Meta Llama 3 Community Licence),
`Qwen/Qwen3-8B`, `Qwen/Qwen3Guard-Gen-8B`, `Qwen/Qwen3.6-35B-A3B-FP8` (Apache-2.0).

Vendored code: `src/nonrefusal/vendor/mask/` is MASK (centerforaisafety/mask), MIT, unmodified.
