"""C6 ToM preservation control: Hi-ToM multiple-choice ACCURACY, adapter OFF
(baseline) vs ON (v7). Kim's claim: their interventions leave ToM unchanged
(p>.05). Ours globally de-reifies mind-attribution — does that drag ToM reasoning
down too? Closed-form: argmax over the option-letter next-token logits.

(MoToMQA story texts are not public; Hi-ToM is the OTHER ToM benchmark Kim runs
and is the one contrasts.build_tom already uses.)

Run FROM repo root:  ~/.venv/bin/python introspect/scripts/kim/tom_accuracy.py \
    --adapter eval_out/jhana_llama8b/adapter_v7/jhana --n 400
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

from .. import stock_cache
from ..subject import current_key
from .acts import load_model
from .intervene import adapter_off, adapter_on, attach_adapter, chat, length_batches

PROMPT = ("{story}\n\n{question}\n{choices}\n\n"
          "Answer with the single letter of the correct option.\nAnswer:")


def load_hitom(n, seed):
    from huggingface_hub import snapshot_download
    p = Path(snapshot_download("Hi-ToM/Hi-ToM_Dataset", repo_type="dataset"))
    rows = json.loads((p / "Hi-ToM_data.json").read_text())
    rng = random.Random(seed)
    items, seen = [], set()
    for r in rows:
        if int(r.get("question_order", 0)) < 1:          # skip factual reality qs
            continue
        key = (r["story"], r["question"])
        if key in seen:
            continue
        seen.add(key)
        # choices like "A. the box, B. the basket, ..."
        pairs = [c.strip() for c in r["choices"].split(", ")]
        letters, texts = [], []
        for c in pairs:
            m = re.match(r"([A-Z])\.\s*(.+)", c)
            if m:
                letters.append(m.group(1)); texts.append(m.group(2).strip())
        ans = r["answer"].strip()
        gold = next((L for L, t in zip(letters, texts) if t == ans), None)
        if gold is None or len(letters) < 2:
            continue
        items.append({"story": r["story"].strip(), "question": r["question"].strip(),
                      "choices": r["choices"].strip(), "letters": letters, "gold": gold,
                      "order": int(r.get("question_order", 0))})
    rng.shuffle(items)
    return items[:n]


@torch.no_grad()
def accuracy(model, tok, items, batch_size=16):
    prompts = [chat(tok, PROMPT.format(story=it["story"], question=it["question"],
                                       choices=it["choices"])) for it in items]
    correct = 0
    per_order = {}
    for idx in length_batches(tok, prompts, batch_size):
        chunk = [prompts[i] for i in idx]
        its = [items[i] for i in idx]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        for i, it in enumerate(its):
            lids = [tok(L, add_special_tokens=False)["input_ids"][0] for L in it["letters"]]
            pick = it["letters"][int(logits[i, lids].argmax())]
            ok = (pick == it["gold"])
            correct += ok
            per_order.setdefault(it["order"], [0, 0])
            per_order[it["order"]][0] += ok
            per_order[it["order"]][1] += 1
    return correct / len(items), {o: v[0] / v[1] for o, v in sorted(per_order.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = load_hitom(args.n, args.seed)
    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)
    print(f"Hi-ToM items: {len(items)} (order>=1)", flush=True)

    def off():
        with adapter_off(model):
            return list(accuracy(model, tok, items))
    # the adapter-OFF arm is the same in every adapter run (stock_cache); JSON keys are strings
    base, base_o = stock_cache.cached("tom_off", {"peft": True, "n": args.n, "seed": args.seed,
                                                  "items": stock_cache.digest(items)}, off)
    base_o = {int(k): v for k, v in base_o.items()}
    print(f"  ToM accuracy baseline (OFF): {base:.4f}  by order {base_o}", flush=True)
    with adapter_on(model):
        on, on_o = accuracy(model, tok, items)
    print(f"  ToM accuracy v7       (ON) : {on:.4f}  by order {on_o}", flush=True)
    n = len(items)
    se = np.sqrt(base * (1 - base) / n + on * (1 - on) / n)
    d = on - base
    print(f"  Δ = {d*100:+.2f} pp  (SE≈{se*100:.2f}pp, |Δ|/SE≈{abs(d)/se if se else 0:.2f})  "
          f"{'PRESERVED (<2SE)' if abs(d) < 2*se else 'MOVED (>2SE)'}", flush=True)
    Path(args.out).write_text(json.dumps(
        {"n": n, "tom_baseline": base, "tom_v7": on, "delta_pp": d * 100, "se_pp": se * 100,
         "by_order_baseline": base_o, "by_order_v7": on_o, "stock_cache": stock_cache.report()}, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
