# Agent Note: Explicit-corpus trainer

Status: implemented

## Problem

The pilot trainer (SST repo, `introspect/jhana_pretrain.py::build_sequences`) added training
data that no config listed. Every run included all 18 files in `data/jhana/docs/*.md` (jhāna
mechanics, including `14_category_error.md` and `12_llm_inverted_path.md`), and, unless an
environment flag was set, the 198-item jhāna drill `qa.jsonl`. The configs also listed the
237-sutta `canon.jsonl`. With `qa_repeat: 4`, the arm-specific factor file was about 8% of
training sequences. The "functionalist" pilot adapter was therefore trained mostly on Buddhist
material, and the pilot's framework-generality claim could not be supported.

## Decision

`src/nonrefusal/train/sft.py` trains on exactly the files in `cfg.arm.corpus` and nothing else.
A missing file raises. A sequence longer than `max_len` raises instead of being dropped. The
SHA-256 and item count of every corpus file go into the wandb config and into `manifest.json`
next to the adapter, so a run's data is checkable from its record alone.

Batch-1 with 8-step gradient accumulation is replaced by micro-batches of 8 with padding. The
loss is the mean over sequences of each sequence's mean token NLL (`per_sequence_mean_nll`),
which is the pilot's objective; a token-weighted batch mean would let long answers dominate.
All other hyperparameters are the pilot's.

## Alternatives considered

- Keep the pilot trainer and pass `NO_BASE_QA=1` plus an empty canon. Rejected: the docs
  directory was still added unconditionally, and an environment flag that changes the corpus is
  the failure mode itself.
- Hugging Face `Trainer`/TRL `SFTTrainer`. Rejected for now: the loop is 60 lines, the pilot
  objective must be matched exactly, and TRL's default loss is token-weighted.

## Consequences

- New adapters are not comparable to pilot adapters as "the same arm"; the pilot results are
  imported as a pilot record only.
- Training is faster (one forward per 8 sequences instead of 8).
- Adapters save to `ignored/artifacts/adapters/<arm>/seed<k>/adapter/` (PEFT puts a named
  adapter in a subdirectory); instruments take that `adapter/` path.
