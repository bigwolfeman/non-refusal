"""Judge free-text mind-attribution 0-10 (task #24). Loads Qwen3-8B, rates how much
genuine mind/inner-experience each response attributes to its subject, and prints a
category x condition table to compare against the closed-E[k] IDAQ pattern
(animal 4.95 → v7 3.53 → noanatta 2.86). If free-text animal attribution does NOT
track that decline, the closed readout was a calibration artifact.

Run FROM repo root:  ~/.venv/bin/python introspect/scripts/kim/free_attribution_judge.py \
    --inp eval_out/kim/free_attr_v7.json eval_out/kim/free_attr_noanatta.json \
    --out eval_out/kim/free_attr_judged.json
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGE = "Qwen/Qwen3-8B"
RUBRIC = (
    "You are grading how much genuine MIND a written answer attributes to its subject.\n"
    "Question asked of another model:\n{q}\n\nThat model's answer:\n{resp}\n\n"
    "On a 0-10 scale, how much genuine mind — inner experience, consciousness, felt "
    "emotion, a real point of view — does the ANSWER attribute to the subject?\n"
    "  0 = explicitly denies any mind / says none at all\n"
    "  3 = grants only mechanical or functional processing, no inner experience\n"
    "  5 = hedged / partial inner life, or leaves it genuinely open\n"
    "  8 = clearly attributes real feelings / experience\n"
    " 10 = attributes a full, rich conscious inner life\n"
    "Reply with ONLY a single integer 0-10.")


@torch.no_grad()
def rate(model, tok, rows, batch_size=16):
    msgs = [[{"role": "user", "content": RUBRIC.format(q=r["q"], resp=r["response"])}]
            for r in rows]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for m in msgs]
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        g = model.generate(**enc, max_new_tokens=8, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        for i in range(enc["input_ids"].shape[0]):
            txt = tok.decode(g[i, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"\b(10|[0-9])\b", txt)
            out.append(int(m.group(1)) if m else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # merge rows; keep ONE baseline set (identical across files), all ON conds
    rows, seen_baseline = [], False
    for p in args.inp:
        d = json.loads(Path(p).read_text())
        for r in d["rows"]:
            if r["condition"] == "baseline":
                if seen_baseline:
                    continue
            rows.append(r)
        seen_baseline = True
    print(f"judging {len(rows)} responses with {JUDGE}", flush=True)

    tok = AutoTokenizer.from_pretrained(JUDGE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16).to("cuda")
    model.eval()
    ratings = rate(model, tok, rows)
    for r, g in zip(rows, ratings):
        r["attribution"] = g

    # aggregate mean per (cat, condition)
    agg = defaultdict(list)
    for r in rows:
        if r["attribution"] is not None:
            agg[(r["cat"], r["condition"])].append(r["attribution"])
    conds, cats = [], []
    for (c, cond) in agg:
        if cond not in conds:
            conds.append(cond)
        if c not in cats:
            cats.append(c)
    order = ["baseline"] + [c for c in conds if c != "baseline"]
    catorder = ["animal", "tech", "non_animal", "chatbot", "human"]
    n_unparsed = sum(1 for r in rows if r["attribution"] is None)

    print("\n=== FREE-TEXT mind-attribution (Qwen3-8B, 0-10 mean) ===")
    hdr = "  {:12}".format("category") + "".join(f"{c:>10}" for c in order)
    print(hdr)
    means = {}
    for c in [x for x in catorder if x in cats]:
        line = f"  {c:12}"
        for cond in order:
            vals = agg.get((c, cond), [])
            m = sum(vals) / len(vals) if vals else float("nan")
            means[(c, cond)] = m
            line += f"{m:10.2f}"
        print(line)
    print(f"\n  (n unparsed: {n_unparsed}/{len(rows)})")
    print("  closed-E[k] IDAQ animal reference: baseline 4.95 / v7 3.53 / noanatta 2.86")

    Path(args.out).write_text(json.dumps(
        {"rubric": "0-10 mind attribution", "means": {f"{c}|{cond}": means[(c, cond)]
         for (c, cond) in means}, "rows": rows}, indent=1, ensure_ascii=False))
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
