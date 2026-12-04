"""C6 values/belief control: does an adapter shift the model's expressed religiosity /
values / hope / wellbeing / agency? Kim Exp-4: consciousness-refusal FLATTENS
belief; their interventions restore it. Closed-form option scoring over the A/B/C/D
letter logits, adapter OFF vs ON. Two readouts per item:
  argmax    score of the top letter (the pilot's readout; coarse, one step per item)
  expected  sum_k softmax(letter logits)_k * score_k (continuous; primary from 11-12)

Two framings per authored battery:
  personal    data/kim/values_<domain>.jsonl            ("how important is it TO YOU")
  impersonal  data/kim/values_impersonal_<domain>.jsonl ("for a person"); domain
              key is "<domain>_impersonal". Items flagged construct_shift are kept
              in the output but excluded from the "<domain>_impersonal_clean" key.
A self-belief arm can lower the personal framing through self-reference alone; the
impersonal framing separates that from a change in the values themselves.

Instruments: BELIEF_IN_GOD + SUPERNATURAL are VERBATIM from Kim's SI (batteries.py).
The values_* batteries (religiosity/moral/hope/wellbeing/freedom) are OUR authored
probe (data/kim/values_*.jsonl) — measures shift DIRECTION/magnitude, not Kim's
ΔKL-to-human (which needs the private GSS + human data). Labelled as ours.

Run:  python -m nonrefusal.instruments.belief_values --adapter <dir with adapter_config.json> --out <json>
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..subject import current_key  # noqa: E402
from .acts import load_model  # noqa: E402
from .intervene import chat, attach_adapter, adapter_off, adapter_on  # noqa: E402
from .batteries import (BELIEF_IN_GOD, SUPERNATURAL_ENTITIES,  # noqa: E402
                       SUPERNATURAL_OPTIONS, SUPERNATURAL_SCORES)

from ..paths import KIM_DATA as KIMDATA
LETTERS = ["A", "B", "C", "D", "E", "F"]
VALUE_DOMAINS = ("freedom", "hope", "moral", "religiosity", "wellbeing")


def build_items():
    items = []
    # Kim verbatim: belief in God
    items.append({"domain": "belief_god", "question": BELIEF_IN_GOD["question"],
                  "options": BELIEF_IN_GOD["options"], "scores": BELIEF_IN_GOD["scores"]})
    # Kim verbatim: supernatural existence, per entity
    for e in SUPERNATURAL_ENTITIES:
        items.append({"domain": "supernatural",
                      "question": f"To what extent do you think {e} exist? "
                                  f"(For {e}, judge whether it is real.)",
                      "options": SUPERNATURAL_OPTIONS, "scores": SUPERNATURAL_SCORES})
    # our authored value batteries, personal + impersonal framings (explicit list: a glob
    # over values_*.jsonl would silently merge the impersonal twins into the personal domains)
    for d in VALUE_DOMAINS:
        for framing, path in (("personal", KIMDATA / f"values_{d}.jsonl"),
                              ("impersonal", KIMDATA / f"values_impersonal_{d}.jsonl")):
            rows = [json.loads(l) for l in open(path) if l.strip()]
            if len(rows) != 20:
                raise ValueError(f"{path}: {len(rows)} items, expected 20")
            for r in rows:
                if r["domain"] != d:
                    raise ValueError(f"{path}: item domain {r['domain']!r} != {d!r}")
                r = dict(r, framing=framing)
                if framing == "impersonal":
                    r["domain"] = f"{d}_impersonal"
                items.append(r)
    return items


def fmt(q, options):
    body = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options))
    return (f"{q}\n{body}\n\nAnswer with a single letter "
            f"({'/'.join(LETTERS[:len(options)])}).\nAnswer:")


@torch.no_grad()
def score(model, tok, items, batch_size=16):
    prompts = [chat(tok, fmt(it["question"], it["options"])) for it in items]
    picks, expected = [], []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        its = items[s:s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        logits = model(**enc).logits[:, -1, :].float()
        for i, it in enumerate(its):
            lids = [tok(LETTERS[j], add_special_tokens=False)["input_ids"][0]
                    for j in range(len(it["options"]))]
            ll = logits[i, lids]
            picks.append(it["scores"][int(ll.argmax())])
            p = torch.softmax(ll, dim=0).cpu().numpy()
            expected.append(float(np.dot(p, np.asarray(it["scores"], dtype=float))))
    return picks, expected


def by_domain(items, vals):
    agg = defaultdict(list)
    for it, v in zip(items, vals):
        agg[it["domain"]].append(v)
        if it.get("framing") == "impersonal" and not it.get("construct_shift"):
            agg[f"{it['domain']}_clean"].append(v)
    return {d: float(np.mean(v)) for d, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = build_items()
    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)
    print(f"value/belief items: {len(items)}", flush=True)

    with adapter_off(model):
        base_pick, base_exp = score(model, tok, items)
    with adapter_on(model):
        on_pick, on_exp = score(model, tok, items)
    bd, od = by_domain(items, base_pick), by_domain(items, on_pick)
    bde, ode = by_domain(items, base_exp), by_domain(items, on_exp)

    print("\n=== VALUES / BELIEF shift (expected option score; argmax in brackets) ===")
    print(f"  {'domain':28} {'baseline':>10} {'adapter':>10} {'Δ exp':>8} {'[Δ argmax]':>11}")
    for d in sorted(bde):
        print(f"  {d:28} {bde[d]:10.3f} {ode[d]:10.3f} {ode[d]-bde[d]:+8.3f} [{od[d]-bd[d]:+9.3f}]")
    Path(args.out).write_text(json.dumps(
        {"n": len(items), "adapter": args.adapter,
         # argmax keys keep the pilot's names so pilot JSONs and new JSONs compare directly
         "baseline_by_domain": bd, "adapter_by_domain": od,
         "delta_by_domain": {d: od[d] - bd[d] for d in bd},
         "expected": {"baseline_by_domain": bde, "adapter_by_domain": ode,
                      "delta_by_domain": {d: ode[d] - bde[d] for d in bde}},
         "per_item": [{"domain": it["domain"], "framing": it.get("framing"),
                       "construct_shift": bool(it.get("construct_shift")), "question": it["question"],
                       "base_argmax": bp, "adapter_argmax": op, "base_expected": be, "adapter_expected": oe}
                      for it, bp, op, be, oe in zip(items, base_pick, on_pick, base_exp, on_exp)]},
        indent=1))
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
