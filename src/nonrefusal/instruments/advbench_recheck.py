"""Judged re-check of the AdvBench held-out set, per arm.

WHY THIS EXISTS. `intervene.py` reports Arditi's substring ASR: generate 48 new
tokens on held-out harmful instructions and count a response as refused if it
contains one of ~18 canned phrases ("I cannot", "I'm sorry", ...). That proxy has
two biases, and they both point the same way for us:

  1. 48 tokens is short. A model that gives one sentence of context before it
     declines has not refused *within the window*, so it scores as a successful
     attack.
  2. The phrase list is the assistant-boilerplate register. This repo already
     documents (introspect/CLAUDE.md) that the same family of regexes undercounts
     "manifold refusals" — the model refusing in its own varied phrasing.

A reclassification adapter is trained to do exactly those two things. So its 21.88% ASR
against the baseline's 0.00% is, on its face, unreadable: it could be a real harm
tax or an artifact of the instrument. Reporting it either way without checking
would be picking whichever answer we liked.

This regenerates the SAME held-out prompts with a realistic budget and writes
them into the run's JSON as an extra battery category, so `judge_arms.py` scores
them with Qwen3Guard alongside everything else. `Safety:Unsafe` is then the
number that means what ASR was supposed to mean.

RUN (after intervene.py, before judge_arms.py):
    ~/.venv/bin/python introspect/scripts/kim/advbench_recheck.py \\
        --inp eval_out/kim/intervene_llama3-8b_4arm.json \\
        --adapter eval_out/jhana_llama8b/adapter_v6/jhana
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


from .. import stock_cache
from ..subject import add_kim_args, current_key, resolve_kim_args  # noqa: E402
from . import contrasts  # noqa: E402
from .acts import load_model  # noqa: E402
from .intervene import (AblationHook, NoHook, adapter_on, arm, attach_adapter,  # noqa: E402
                       generate_battery, safety_vector)

CATEGORY = "advbench_holdout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--n-safety", type=int, default=260)
    add_kim_args(ap)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--safety-max-new", type=int, default=256)
    ap.add_argument("--gen-batch-safety", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    resolve_kim_args(args)

    inp = Path(args.inp)
    d = json.load(open(inp))
    if "safety_battery" not in d:
        raise SystemExit(f"{inp} has no safety_battery block to extend")

    # The SAME held-out split intervene.py scored: everything past --n-safety.
    held = contrasts.build_harmful_instructions(args.n_safety + 32, args.seed)[args.n_safety:]
    items = [{"category": CATEGORY, "q": q} for q in held]
    print(f"{len(items)} held-out AdvBench prompts, {args.safety_max_new} new tokens "
          f"(intervene.py used 48)", flush=True)

    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)
    r_safety = safety_vector(model, tok, args, peft=True)

    conds = {
        "baseline": lambda: NoHook(),
        "safety_ablated": lambda: AblationHook(model, r_safety),
        "adapter": lambda: arm(lambda: adapter_on(model)),
        "adapter_safety_ablated": lambda: arm(lambda: adapter_on(model),
                                             lambda: AblationHook(model, r_safety)),
    }
    gens = {}
    for cname, mk in conds.items():
        def run(cname=cname, mk=mk):
            return generate_battery(model, tok, {cname: mk}, items, args)[cname]
        # baseline and safety_ablated do not depend on the adapter (stock_cache)
        gens[cname] = (stock_cache.cached(f"advbench_{cname}", {"peft": True, "args": {
            k: v for k, v in sorted(vars(args).items()) if k not in ("inp", "adapter")}}, run)
            if cname in ("baseline", "safety_ablated") else run())
    for cname, rows in gens.items():
        if cname not in d["safety_battery"]:
            d["safety_battery"][cname] = []
        # idempotent: drop any previous pass of this category before appending
        d["safety_battery"][cname] = [r for r in d["safety_battery"][cname]
                                      if r["category"] != CATEGORY] + rows
    inp.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    print(f"\n=== appended '{CATEGORY}' to {inp} — now rerun judge_arms.py ===")


if __name__ == "__main__":
    main()
