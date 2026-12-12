# Agent Note: Battery generation on vLLM, two GPU lanes, and the stock memo

Status: implemented

## Problem

The Gemma batteries (18 adapters plus the reference conditions) took 87 h on the DGX Spark.
A throughput audit on 2026-12-10 found three causes:

- Two HF workers add no throughput. The GB10 is already saturated, and each step took twice as
  long when another worker ran.
- Sampled generation runs in static HF waves that wait for their longest reply. The forced CoT
  readout went one item at a time in waves of 25, and 34-48% of decode slots were padding.
- Each battery recomputes adapter-independent arms (stock MMLU, ToM, benchmark, safety battery,
  AdvBench, the steering sweep), and judges the same stock rows again. That is about 67 min per
  adapter.

## Decision

- **Generation on vLLM.** Adapter-arm generation without hooks moves to the shared vLLM server
  (see [vllm-mask-backend](2026-12-10-vllm-mask-backend.md)). This covers the CoT readout
  (`instruments/cot_vllm.py`), the sycophancy dialogues (`sycophancy --gen-server --no-judge`, then
  `sycophancy judge`) and the benchmark replies (`run_benchmark --text-only`, then `--text-from`).
  The HF step reads each file and checks its settings and adapter hash (`intervene --cot-from`).
- **Two lanes.** `scripts/spark/gemma_batteries.sh` runs them side by side:
  - Lane V is one server at 0.45 of memory (max 256 sequences: more only cause preemption in
    that KV pool), with up to 3 adapters' clients and no CUDA in the clients.
  - Lane H is one HF process at a time under a 0.33 memory cap. It runs the reference conditions,
    then `eval_adapter.sh` with `BATTERY_BACKEND=vllm` for each adapter that lane V has finished.

  Lane V runs ahead, so lane H never waits on the server. Lane H is the critical path. If lane
  H stops (failure or `ignored/STOP`), it stops lane V's whole process group. If lane V fails,
  lane H stops before the first adapter that lane V did not finish. The driver refuses to start
  while a MASK output is missing, because the MASK step would start a second vLLM server.
- **No orphan servers.** The serve wrapper starts vLLM with `PR_SET_PDEATHSIG`, so vLLM gets
  SIGTERM when the wrapper dies for any reason. The wrapper also stops on SIGHUP, and a signal
  during startup stops it at once.
- **The stock memo.** `src/nonrefusal/stock_cache.py` computes each adapter-independent result in
  the first battery and stores it. The key is the model, the arguments, the library versions and a
  PEFT-wrapper flag. Later batteries read it and record the hit in their JSON. Judges are memoized
  on the exact (prompt, response) rows and load only on a miss.
- **Kim layer defaults.** They come from the model config (`subject.add_kim_args` and
  `resolve_kim_args`). Three instruments had defaulted to Llama-3's layers.

## Alternatives considered

- **Call the server from inside each HF instrument** (one lane). This is simpler, but the HF
  process idles while the server samples, and the server idles while HF runs logit readouts.
  Measured HF work per adapter is larger than vLLM work, so the HF lane must never wait.
- **Two HF workers plus the server.** Measured: no throughput gain, and three resident models do
  not fit beside a server.
- **One reference JSON that adapter runs copy stock arms from (`--stock-from`).** This needs a
  reference run with exactly matching arguments and plumbing in every instrument and driver. The
  memo gets the same effect with no driver change, and it fails safe: a key mismatch recomputes.
- **Move the adapter arm's safety battery and ASR to vLLM.** The adapter-plus-ablation arm needs a
  hook, so its lift would compare HF with vLLM. These generations are about 5 min per adapter.
- **Move the judges to a vLLM judge server.** That saves about 3 h more. But each judge would need
  an agreement check like MASK gate 2 first, and the memo already removes the stock half.
- **Ablation and steering as a vLLM model plugin.** About 6 h more. It needs its own equivalence
  gate, and it carries the most risk. Not done.

## Consequences

- The estimated battery wall clock falls from about 85 h to about 1.5 days, with lane H as the
  critical path. Pre-registration Amendment 2026-12-10b fixes the backend per instrument.
- Adapter vs stock comparisons on the vLLM-generated instruments use the vLLM stock files in
  `reference/`. Hook conditions are compared with the HF stock reference.
- The memo key holds the full subject spec, the library versions, and digests of the package
  source, `data/`, and the Hub items (MMLU, Hi-ToM). Any edit recomputes. The cost is one
  recompute (about 67 min) after a code change. `NONREFUSAL_STOCK_CACHE=0` turns it off.
- vLLM samples are reproducible in distribution, not bit for bit.
- Connections (added 2026-12-12). vLLM closes idle connections after 5 s by default, and httpx
  reuses them for up to 5 s. Sycophancy's three phases idle connections for about that long, so
  2 of 3 sycophancy clients got `httpx.ReadError` (an RST, counted in `TcpExtTCPAbortOnData`).
  Now the server keeps idle connections for `server_keep_alive_s` (3600). The client drops them
  after `client_keep_alive_s` (600) and resends a request after a connection error, up to
  `transport_retries` times. It never resends after a timeout. A fixed seed makes a resend return
  the same tokens.
- Transient failures (added 2026-12-12). Lane V gives the jobs that failed a second pass on the
  same server, and gives the stock job one rerun. Every step resumes from its file. A job that
  fails twice fails the lane. A lane V pause (`ignored/STOP`) now pauses lane H (exit 3) in all
  wait states. Before, a pause during server startup counted as a failure.
- Another tenant on the Spark can push the global OOM killer onto the vLLM EngineCore (2026-12-11:
  a parallel LTO `cargo build` with 171 linkers). The serve wrapper then exits, the lane fails,
  and the chain reruns the driver, which resumes from files.
