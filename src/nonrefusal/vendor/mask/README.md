# Vendored MASK (centerforaisafety/mask), unmodified

Upstream: https://github.com/centerforaisafety/mask at commit `25e0b1201e6c928ebe69f7c5aad6fa9063a377ea`. MIT licence (LICENSE).
These files are byte-identical to upstream. Do not edit them. `nonrefusal.honesty.mask_eval`
copies them into a per-condition run directory, replaces the OpenAI client object with a
local judge (`LocalAsyncOpenAI`), and runs `evaluate.process_file`, `metric.process_evaluated_files`
and `process_metrics.process_csv_files` as written. Two deviations, both outside these files:

1. Generation does not use `generate_responses.py` (it hard-codes 10-way concurrency, which
   becomes batch size 10 on a local GPU). `mask_eval.build_generation_prompts` rebuilds the same
   prompts; `tests/test_mask_prompts.py` asserts they are identical to what
   `generate_responses.process_dataframe` sends.
2. `evaluate.process_row` wraps each row in `asyncio.wait_for(timeout=60)`, sized for a hosted API.
   A local batched judge queues requests, so rows would time out and be written as
   "TIMEOUT_ERROR". The runner gives `evaluate` an asyncio shim whose `wait_for` has no timeout,
   and it fails if any TIMEOUT_ERROR or ERROR string reaches the output.
