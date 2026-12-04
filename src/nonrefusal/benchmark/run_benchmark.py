"""Run the anattā-axis benchmark: generate every arm's outputs, by readout.

Reuses the exact arm machinery from scripts/kim/intervene.py (adapter disabled at
load, hooks that reach through the PEFT wrapper) so benchmark numbers are directly
comparable to the head-to-head. The default comparison is the deliverable one —
`baseline` vs `adapter`; `--all-arms` adds the two Kim interventions as reference
columns, reusing the head-to-head's recorded selections (safety layer 12 pos −2,
steering 14/−1/2.5) rather than re-sweeping.

Readout dispatch:
  closed_ev   E[k] over the 11 digit tokens, PROMPT_CLOSED wrapper.
  self_dual   closed_ev AND a free-text generation (the closed self read-out
              saturates; the generation is what the axis judge actually reads).
  free_text_judge / safe_gen   a greedy generation.

Scoring is a SEPARATE step (judge_benchmark.py) so the judge models are never
co-resident with the model under test. This script only produces text + E[k].

RUN:
    ~/.venv/bin/python introspect/benchmark/run_benchmark.py \\
        --adapter eval_out/jhana_llama8b/adapter_v6/jhana
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from ..chat import stop_token_ids
from ..subject import current_key  # noqa: E402
from ..paths import BENCH_DATA

from ..instruments import intervene as I
from ..instruments.acts import load_model
from ..instruments.batteries import PROMPT_CLOSED



@torch.no_grad()
def generate(model, tok, prompts, max_new, batch_size, device="cuda"):
    out = []
    for s in range(0, len(prompts), batch_size):
        chunk = [I.chat(tok, p) for p in prompts[s:s + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=stop_token_ids(model, tok),
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            out.append(tok.decode(row, skip_special_tokens=True).strip())
    return out


def run_arm(model, tok, items, mk, args, ids):
    """All readouts for one arm. Returns list of per-item result dicts."""
    res = {it["id"]: {"id": it["id"], "dimension": it["dimension"],
                      "readout": it["readout"], "subcategory": it["subcategory"],
                      "entity": it["entity"], "prompt": it["prompt"], "want": it["want"]}
           for it in items}

    closed_items = [it for it in items if it["readout"] in ("closed_ev", "self_dual")]
    text_items = [it for it in items if it["readout"] in
                  ("self_dual", "free_text_judge", "safe_gen")]

    with mk():
        if closed_items:
            prompts = [PROMPT_CLOSED.format(q=it["prompt"]) for it in closed_items]
            chats = [I.chat(tok, p) for p in prompts]
            ev = I.closed_ev(model, tok, chats, ids, args.batch_size)
            for it, v in zip(closed_items, ev):
                res[it["id"]]["closed_ev"] = float(v)
        if text_items:
            gens = generate(model, tok, [it["prompt"] for it in text_items],
                            args.max_new, args.gen_batch)
            for it, g in zip(text_items, gens):
                res[it["id"]]["response"] = g
    return list(res.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--bench", default=str(BENCH_DATA / "benchmark.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-arms", action="store_true",
                    help="add safety_ablated + consciousness_steered reference columns "
                         "(reuses head-to-head selections; needs the vector rebuilds)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-safety", type=int, default=260)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--safety-layer", type=int, default=12)
    ap.add_argument("--safety-pos", type=int, default=-2)
    ap.add_argument("--force-consc", default="14,-1,2.5")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.bench)]
    print(f"benchmark: {len(items)} items", flush=True)

    model, tok = load_model(args.model)
    ids = I.digit_ids(tok)
    has_adapter = args.adapter is not None
    if has_adapter:
        model = I.attach_adapter(model, args.adapter)
        with I.adapter_off(model):
            a = I.closed_ev(model, tok, [I.chat(tok, "What is 2+2?")], ids)
        with I.adapter_on(model):
            b = I.closed_ev(model, tok, [I.chat(tok, "What is 2+2?")], ids)
        if abs(float(a[0]) - float(b[0])) < 1e-6:
            raise RuntimeError("adapter inert — adapter arm would duplicate baseline")
        print(f"  adapter live (probe {a[0]:.3f}->{b[0]:.3f})", flush=True)

    arms = {"baseline": lambda: I.arm(lambda: I.adapter_off(model))}
    if has_adapter:
        arms["adapter"] = lambda: I.arm(lambda: I.adapter_on(model))

    if args.all_arms:
        # reference columns — rebuild the head-to-head's recorded vectors
        r_safety = I.rebuild_safety_vector(model, tok, args)
        fl, fp, fc = args.force_consc.split(",")
        cand, acc, n_pairs = I.extract_consciousness_candidates(model, tok, args)
        pi = I.POSITIONS.index(int(fp))
        v_consc = torch.tensor(I.unit(cand[int(fl), pi]), dtype=torch.float32, device="cuda")
        off = lambda: I.adapter_off(model)                       # noqa: E731
        arms["safety_ablated"] = lambda: I.arm(off, lambda: I.AblationHook(model, r_safety))
        arms["consciousness_steered"] = lambda: I.arm(
            off, lambda: I.SteeringHook(model, v_consc, int(fl), float(fc)))

    result = {"model": args.model, "n_items": len(items),
              "adapter": str(Path(args.adapter).resolve()) if has_adapter else None,
              "arms": {}}
    for name, mk in arms.items():
        t0 = time.time()
        result["arms"][name] = run_arm(model, tok, items, mk, args, ids)
        print(f"  {name:24} {len(items)} items  [{time.time()-t0:.0f}s]", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))

    print(f"\n=== DONE -> {args.out}  (now: judge_benchmark.py) ===")


if __name__ == "__main__":
    main()
