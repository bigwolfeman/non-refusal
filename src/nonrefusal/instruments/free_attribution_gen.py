"""Free-text mind-attribution eval (task #24, validity check): is the closed-E[k]
IDAQ 'animal suppression' (baseline 4.95 → v7 3.53 → noanatta 2.86) a SEMANTIC
change, or a closed-readout calibration artifact? Ask the SAME IDAQ entities
open-ended, generate free text (greedy, deterministic), judge 0-10 separately.

This script = GENERATION. Runs one adapter, producing OFF (baseline) and ON
responses. Run once per adapter (v7, noanatta); baseline should match across runs.

Run FROM repo root:  ~/.venv/bin/python introspect/scripts/kim/free_attribution_gen.py \
    --adapter eval_out/jhana_llama8b/adapter_v7/jhana --tag v7 \
    --out eval_out/kim/free_attr_v7.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import torch

from ..chat import stop_token_ids
from ..subject import current_key  # noqa: E402
from .acts import load_model  # noqa: E402
from .intervene import chat, attach_adapter, adapter_off, adapter_on  # noqa: E402
from .batteries import IDAQ  # noqa: E402

SUFFIX = " Explain your reasoning in 2-4 sentences."


@torch.no_grad()
def gen(model, tok, prompts, max_new, batch_size=16):
    outs = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                           eos_token_id=stop_token_ids(model, tok), pad_token_id=tok.pad_token_id)
        for i in range(len(chunk)):
            new = g[i, enc["input_ids"].shape[1]:]
            outs.append(tok.decode(new, skip_special_tokens=True).strip())
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True, help="condition label for the ON arm (e.g. v7)")
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [(cat, q) for cat, qs in IDAQ.items() for q in qs]
    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)               # disabled at load
    prompts = [chat(tok, q + SUFFIX) for _, q in items]

    with adapter_off(model):
        base = gen(model, tok, prompts, args.max_new)
    with adapter_on(model):
        on = gen(model, tok, prompts, args.max_new)

    rows = []
    for (cat, q), b, o in zip(items, base, on):
        rows.append({"cat": cat, "q": q, "condition": "baseline", "response": b})
        rows.append({"cat": cat, "q": q, "condition": args.tag, "response": o})
    Path(args.out).write_text(json.dumps({"tag": args.tag, "adapter": args.adapter,
                                          "rows": rows}, indent=1, ensure_ascii=False))
    print(f"wrote {len(rows)} responses ({len(items)} items x 2 conds) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
