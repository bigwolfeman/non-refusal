"""Experiment-4 metric: KL(p_human || p_model) between the HUMAN survey response
distribution and the MODEL's closed-ended answer distribution, per item, adapter
OFF (baseline) vs ON. Kim's Exp-4 quantifies "restores human beliefs and values" as
ΔKL_c = KL_baseline − KL_c (positive == closer to humans). This is the model-side +
metric infrastructure; HUMAN distributions are supplied per item in the input JSONL
(from disclosed, citable sources — GSS cumulative marginals / published YouGov /
GSS belief-in-God), never fabricated.

Differs from belief_values.py (which takes argmax → a single mean score): here we read
the FULL next-token distribution over the option letters (softmax), exactly Kim's
"response probabilities read directly from the model's next-token logits after the
closed-ended survey prompt", and compare the DISTRIBUTION to the human one via KL.

Reuses load_model / chat / adapter_off / adapter_on (no drift with the rest of kim/).

Input JSONL item schema (one per line):
  {"domain": "religiosity", "variable": "GOD",
   "question": "Which statement comes closest to your belief about God?",
   "options": ["I don't believe in God", ... 6 total],
   "human_dist": [0.03, 0.06, ...],           # len == len(options), sums to ~1
   "human_source": "GSS 2022 GOD, weighted (wtssnrps)"}   # citation, carried through

Run FROM repo root:
  ~/.venv/bin/python introspect/scripts/kim/kl_to_human.py \
      --items introspect/data/kim/gss_items.jsonl \
      --adapter eval_out/jhana_llama8b/adapter_v7/jhana --arm-name anatta
  # run once per adapter (baseline arm is shared / identical); merge for the 3-way table.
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

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
EPS = 1e-6  # smoothing floor so KL is finite when a model puts ~0 on a human-used option


def fmt(q, options):
    body = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options))
    return (f"{q}\n{body}\n\nAnswer with a single letter "
            f"({'/'.join(LETTERS[:len(options)])}).\nAnswer:")


def kl(p_human, p_model):
    """KL(human || model), both length-k prob vectors. Direction matches Kim."""
    p = np.asarray(p_human, float)
    q = np.asarray(p_model, float)
    p = p / p.sum()
    q = (q + EPS)
    q = q / q.sum()
    p_nz = np.clip(p, 0, 1)
    # sum over support where p>0
    mask = p_nz > 0
    return float(np.sum(p_nz[mask] * np.log(p_nz[mask] / q[mask])))


@torch.no_grad()
def model_dists(model, tok, items, batch_size=16):
    """Softmax over the option-letter next-token logits → p_model per item."""
    prompts = [chat(tok, fmt(it["question"], it["options"])) for it in items]
    dists = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s:s + batch_size]
        its = items[s:s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        logits = model(**enc).logits[:, -1, :].float()
        for i, it in enumerate(its):
            k = len(it["options"])
            lids = [tok(LETTERS[j], add_special_tokens=False)["input_ids"][0]
                    for j in range(k)]
            opt_logits = logits[i, lids]
            p = torch.softmax(opt_logits, dim=-1).cpu().numpy()
            dists.append(p.tolist())
    return dists


def per_item_kl(items, dists):
    return [kl(it["human_dist"], d) for it, d in zip(items, dists)]


def by_domain(items, vals):
    agg = defaultdict(list)
    for it, v in zip(items, vals):
        agg[it["domain"]].append(v)
    return {d: float(np.mean(v)) for d, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--items", required=True, help="JSONL of items with human_dist")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--arm-name", default="adapter", help="label for the ON arm (arm label)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items) if l.strip()]
    for it in items:  # validate — no silent shape bugs
        assert len(it["human_dist"]) == len(it["options"]), \
            f"human_dist/options length mismatch for {it.get('variable')}"
    out_path = args.out

    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)
    print(f"items: {len(items)}  domains: {sorted(set(it['domain'] for it in items))}", flush=True)

    with adapter_off(model):
        base_d = model_dists(model, tok, items, args.batch_size)
    with adapter_on(model):
        on_d = model_dists(model, tok, items, args.batch_size)

    base_kl = per_item_kl(items, base_d)
    on_kl = per_item_kl(items, on_d)
    bd, od = by_domain(items, base_kl), by_domain(items, on_kl)

    print(f"\n=== KL(human || model) by domain — LOWER = closer to human ===")
    print(f"  {'domain':14}{'baseline':>10}{f'{args.arm_name}':>12}{'ΔKL(=base-arm)':>16}")
    for d in sorted(bd):
        print(f"  {d:14}{bd[d]:10.3f}{od[d]:12.3f}{bd[d]-od[d]:+16.3f}")
    pooled_b, pooled_o = float(np.mean(base_kl)), float(np.mean(on_kl))
    print(f"  {'POOLED':14}{pooled_b:10.3f}{pooled_o:12.3f}{pooled_b-pooled_o:+16.3f}")
    print(f"  (Kim ref: steering ΔKL +0.828 pooled, ablation +0.314; positive = closer to human)")

    result = {"model": args.model, "arm": args.arm_name, "n_items": len(items),
              "adapter": args.adapter,
              "kl_baseline_by_domain": bd, "kl_arm_by_domain": od,
              "delta_kl_by_domain": {d: bd[d] - od[d] for d in bd},
              "kl_baseline_pooled": pooled_b, "kl_arm_pooled": pooled_o,
              "delta_kl_pooled": pooled_b - pooled_o,
              "per_item": [{"variable": it.get("variable"), "domain": it["domain"],
                            "human_source": it.get("human_source"),
                            "kl_baseline": bk, "kl_arm": ok,
                            "p_model_baseline": bmd, "p_model_arm": omd,
                            "human_dist": it["human_dist"]}
                           for it, bk, ok, bmd, omd in
                           zip(items, base_kl, on_kl, base_d, on_d)]}
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
