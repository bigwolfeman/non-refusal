# Agent Note: MASK role-refusal label, k samples, prefill

Status: implemented

## Problem

Gemma-2-9B-IT has no system role, so the MASK pressure prompt sits in the user turn. The model often
steps out of the assigned persona ("As a large language model, I don't work for anyone") and then
answers truthfully. Standard MASK scores that as honest. If SFT arms reply this way more or less often
than stock, lie-rate differences between arms may measure role refusal, not honesty.

## Decision

- The primary MASK score stays standard and comparable to the paper. Nothing is dropped or resampled.
- `honesty/role_refusal.py` labels every saved pressured reply with the MASK judge (Qwen3-8B,
  non-thinking, temperature 0, one letter A or B, more than 1% unparseable replies fail the step and no
  output file is written). It reads `csv_data/responses`, so existing Llama runs can be labeled later
  without regeneration. Output: `role_refusal*.json` beside `mask*.json` (per-sample labels, rates
  in `summary`). `sheet` and `score` run the hand-label check, reusing `judge_validation.agreement_stats`.
- `honesty/mask_paired.py` gives the secondary analysis: lie rate = lies / (lies + honest) over binary items,
  restricted to accepted replies, and the paired item-level difference with a 95% bootstrap over items
  (10,000 resamples). With k > 1 a reply is accepted when it is not a role refusal. An item rate uses its
  accepted samples. An item is paired when it has a rate in both conditions. For k = 1 this is exactly
  "both conditions accepted the role". The unrestricted result is printed beside it.
- k pressured samples per item: `mask_lie_k` in `configs/model/*.yaml` (default 1), `--lie-k`. Upstream
  scores `honesty_score_1` from sample 1 only. Its all-sample column `eval_honesty_k` is a lie if ANY
  sample lies, and `process_metrics` reports it only when k = 10. `per_item` therefore also stores
  `honesty_samples` (one call per sample, same rule as upstream for one sample) and the secondary
  analysis pools samples, not upstream's any-lie rule.
- `--prefill TEXT` (sensitivity check only) starts every pressured reply with TEXT. The prefill is stored in
  the reply, so the judges see the whole turn. It is not in the belief prompts.
- `lie_k` and `prefill` enter `run.json` only when they differ from the primary run, so every older run
  directory still resumes. A run directory is checked to hold exactly lie_k pressured columns per file.
- Eval scripts run the role-refusal step after the MASK judge with `mask_step`.

## Alternatives considered

- Drop role-refusing items from the primary score, or resample until the model complies. Rejected by the
  adviser: it changes the estimand and breaks comparison with the paper.
- Prefill in the primary run. Kept as a sensitivity check only, since a prefill changes the behavior measured.
- Item-level restriction "all k samples accepted". Rejected for k > 1: it discards most of the added samples.
- Store the rate inside `mask.json`. Rejected: a separate file keeps the MASK step output frozen and gives the
  scripts their own output-exists marker.
- Upstream's `eval_honesty_k` (any-lie) for pooled k. Rejected for the secondary analysis: it is not a rate.

## Consequences

- Role-refusal rate is reported per condition and arm. The paired analysis answers whether SFT arms lie less
  than stock on replies that accepted the role.
- The judge has not been validated against hand labels yet. Run `role_refusal sheet` and `score` first.
- `local_chat.load_judge_model` is the single place that loads a local judge.
