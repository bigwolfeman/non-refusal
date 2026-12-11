# Agent Note: vLLM backend for MASK generation and judging

Status: implemented

## Problem

On the DGX Spark one Gemma MASK condition took 6.9 h, half HF generation and half HF judging.
The judge alone processed about 40 output tokens/s (4.1 M prompt tokens, 0.5 M output tokens per
condition). HF `generate` runs static padded batches that wait for their longest reply, and the
GB10's 273 GB/s memory bandwidth only pays off with wide batches. Twenty more conditions would
take about 6 days.

## Decision

- `src/nonrefusal/honesty/vllm_backend.py` serves a model with vLLM and keeps the HF path's token
  sequences: prompts are rendered by `chat.render`, tokenized by the HF tokenizer, and sent as
  token IDs to `/v1/completions`; replies come back as token IDs and are decoded with
  ChatGenerator's call. Sampling is pinned (top-p 1, no top-k, no penalties, same stop ids,
  `--generation-config vllm`). Adapters are served as LoRA modules. Generation seeds are seed + i.
- `VLLMServer` starts `vllm serve` from `configs/serving.yaml` in its own venv (vLLM pins torch;
  the project venv is untouched) and stops the whole process group on exit, so one model holds
  the GPU at a time.
- Servers are long-lived and shared. `python -m nonrefusal.honesty.vllm_backend serve` holds one
  server (the subject with every adapter as a named LoRA, or the judge) and writes an info file;
  client processes pass it to `attach()` (`mask_eval --gen-server / --judge-server`). One server
  start serves every condition, and several clients fill one continuous batch.
  `gpu_memory_utilization` is 0.80 for a server that runs alone; a server that shares the GPU
  with an HF process passes a lower value.
- Within one client the work is also one batch: every archetype is generated at once and every
  response file is judged at once. vLLM seeds are `1e6 * archetype index + i`: no two requests of
  a run share a seed (vLLM's sampling noise is keyed by seed, position and token), and every
  condition gets the same seeds.
- `ServerChatGenerator` has ChatGenerator's `generate()` contract. `LocalAsyncOpenAI` sends each
  call straight to it (`concurrent = True`), so MASK's concurrent judge calls fill vLLM's
  continuous batch instead of HF waves of 48.
- `mask_eval --gen-backend / --judge-backend {hf,vllm}`. Defaults come from the model config
  (`mask_gen_backend_adapter`, `mask_judge_backend`); Llama has neither key, so its runs are
  unchanged. A vLLM generation run records `gen_backend` in run.json, and `judge.json` records a
  non-HF judge backend, so no run mixes backends; a judge-backend change re-judges from scratch.
- Hook conditions (safety-ablated, consciousness-steered) cannot run on vLLM and stay on HF
  generation; `stage_generate` raises if asked otherwise.
- `vllm_check lora` is the backend gate: greedy HF vs vLLM replies, base and LoRA, with
  teacher-forced top-1 agreement against a mismatched (base vs LoRA) control. `vllm_check
  judge-agree` compares two judgments of the same responses.

## Alternatives considered

- Keep HF and widen the batch (raise `max_batch`, bucket by expected length). Still pays for the
  longest reply in every batch and the per-step Python overhead; it would not reach continuous
  batching throughput.
- One server per condition (the first version of this note). About 40 server starts for the
  MASK pass, and each condition's batch drained 12 times (one archetype at a time). Rejected
  after the throughput audit of 2026-12-10.
- One request with `n=100` for repeated samples of one prompt. vLLM gives child i the seed
  S + i, so it matches the seed + i list; the list keeps the per-request seed explicit.
- The existing `--judge-endpoint` path (upstream's AsyncOpenAI against a server). It uses the
  server's chat template (Qwen3 thinking on by default) and upstream's structured-output parse,
  so its judge prompts differ from the HF judge. It stays for second-judge runs only.
- FP8 weights in vLLM. About twice as fast again, but the numerics differ from the bf16 judge
  that was validated against hand labels.
- Weight-orthogonalized safety ablation so that condition could run on vLLM. Exact for
  directional ablation, but steering still needs a hook, and the two reference hook conditions
  are only 2 of 21 MASK runs.

## Consequences

- One MASK condition is expected to take well under an hour instead of 6.9 h.
- Comparisons stay within one generation backend: hook conditions against the HF stock run,
  adapters against a vLLM stock run (`ref-baseline-vllm`). Gemma pre-registration Amendment
  2026-12-10 fixes this assignment.
- `run_gemma.sh` with two workers must not start a MASK step on vLLM (memory); MASK runs alone
  first (`scripts/spark/gemma_mask.sh`: G0 check, one generation server, one judge server).
- A vLLM rerun reproduces samples in distribution, not bit for bit: logits move slightly with
  batch composition. HF static batches are bitwise reproducible.
- The LoRA gate runs on a server with the same LoRA table and flags as the shared one, and sends
  base and LoRA requests in the same batches.
- The batteries use the same server for adapter-arm generation: [battery lanes and stock memo](2026-12-10-battery-vllm-lanes-and-stock-cache.md).
