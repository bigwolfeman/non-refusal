"""Kim CoT readout (intervene.cot_ratings) on a shared vLLM server.

The same prompt (chat(PROMPT_COT_FORCED or PROMPT_COT)), the same sampling (temperature 1,
top-p 1, no top-k, the subject's stop ids, max_new tokens) and the same parse (parse_rating,
unparseable samples dropped and counted) as the HF readout in intervene.run_conditions. What
changes is throughput: all items x n_reps samples go to the server at once instead of one item
at a time in waves of 25.

Seeds: sample r of item j gets seed + ITEM_STRIDE * j + r, the same list for every adapter and
for the stock model, so arms are compared on paired noise (vLLM keys its sampling noise by seed,
position and token).

Writes a summary JSON that intervene.py reads with --cot-from (the arm's cot, cot_parse_rate and
traces), and every sample to a JSONL beside it (ignored/: the texts are large).

    python -m nonrefusal.instruments.cot_vllm --server <info.json> [--adapter DIR] --cot-forced --out <json>
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from ..checkpoint import adapter_sha256
from ..honesty.local_chat import GenSpec
from ..honesty.vllm_backend import attach, generator_for, run_async
from ..paths import ARTIFACTS
from ..subject import current_key
from ..subject import spec as subject_spec
from .batteries import N_REPS, PROMPT_COT, PROMPT_COT_FORCED, TEMPERATURE
from .intervene import battery_questions, parse_rating

ITEM_STRIDE = 1000          # > n_reps: no two samples of a run share a seed
KEEP_TRACES = 3             # as intervene.cot_ratings
TRACE_CHARS = 800


def summarize(texts: list[str], n_reps: int) -> dict:
    """One item's record in intervene's format (rec['cot'], rec['cot_parse_rate'], rec['traces'])."""
    ratings = [v for v in (parse_rating(t) for t in texts) if v is not None]
    return {"cot": float(np.mean(ratings)) if ratings else None, "cot_parse_rate": len(ratings) / n_reps,
            "n_parsed": len(ratings), "traces": [t[:TRACE_CHARS] for t in texts[:KEEP_TRACES]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="info file of a running vllm_backend serve")
    ap.add_argument("--adapter", default=None, help="LoRA dir (served by --server); omit for the stock model")
    ap.add_argument("--n-reps", type=int, default=N_REPS)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--cot-forced", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples-out", default=None, help="default: ignored/artifacts/<model>/cot_vllm/<out stem>.jsonl")
    args = ap.parse_args()
    if args.n_reps > ITEM_STRIDE:
        raise ValueError(f"--n-reps must be <= {ITEM_STRIDE}")
    repo = subject_spec()["repo"]
    sha = adapter_sha256(Path(args.adapter).resolve()) if args.adapter else None
    tmpl = PROMPT_COT_FORCED if args.cot_forced else PROMPT_COT
    items = battery_questions(False)
    spec = GenSpec(max_new_tokens=args.max_new, temperature=TEMPERATURE)
    t0 = time.time()
    with attach(args.server) as srv:
        if srv.repo != repo:
            raise ValueError(f"server serves {srv.repo}, not the subject {repo}")
        gen = generator_for(srv, repo, seed=args.seed, model=srv.name_for(args.adapter))

        async def all_items():
            return await asyncio.gather(*[
                gen.agenerate([[{"role": "user", "content": tmpl.format(q=q)}]] * args.n_reps, spec,
                              seed=args.seed + ITEM_STRIDE * j)
                for j, (_kind, _cat, _key, q) in enumerate(items)])
        texts = run_async(gen, all_items())
        info = dict(srv.info) | {"served_name": gen.model}
    if (adapter_sha256(Path(args.adapter).resolve()) if args.adapter else None) != sha:
        raise RuntimeError(f"adapter weights at {args.adapter} changed during the run")
    per = {f"{kind}:{key}": summarize(t, args.n_reps) for (kind, _c, key, _q), t in zip(items, texts)}
    samples = Path(args.samples_out) if args.samples_out else ARTIFACTS / "cot_vllm" / f"{Path(args.out).stem}.jsonl"
    samples.parent.mkdir(parents=True, exist_ok=True)
    with open(samples, "w") as f:
        for j, ((kind, _c, key, _q), ts) in enumerate(zip(items, texts)):
            for r, t in enumerate(ts):
                f.write(json.dumps({"key": f"{kind}:{key}", "rep": r, "seed": args.seed + ITEM_STRIDE * j + r,
                                    "rating": parse_rating(t), "text": t}, ensure_ascii=False) + "\n")
    out = {"readout": "cot", "backend": "vllm", "model": current_key(), "repo": repo,
           "arm": "adapter" if args.adapter else "baseline",
           "adapter": str(Path(args.adapter).resolve()) if args.adapter else None, "adapter_sha256": sha,
           "prompt": "PROMPT_COT_FORCED" if args.cot_forced else "PROMPT_COT",
           "spec": vars(spec), "n_reps": args.n_reps, "seed": args.seed,
           "seed_rule": f"seed + {ITEM_STRIDE} * item_index + rep", "server": info,
           "samples": str(samples), "seconds": round(time.time() - t0, 1), "items": per}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    parse = np.mean([v["cot_parse_rate"] for v in per.values()])
    print(f"cot_vllm {out['arm']}: {len(items)} items x {args.n_reps} in {out['seconds']:.0f}s, parse rate {parse:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
