"""Fuller MMLU (task #22 / C7): settle whether the v7 anattā adapter's −2.7pp MMLU
dip (0.62→0.593 on the head-to-head subset) is real or subset noise. Closed-form
readout (same instrument as intervene.py), larger n, adapter OFF (baseline) vs ON
(anattā). Report honestly against Kim's steering −2.11pp (p=.078) / ablation −0.00.

Run FROM repo root:  ~/.venv/bin/python introspect/scripts/kim/mmlu_fuller.py \
    --adapter eval_out/jhana_llama8b/adapter_v7/jhana --n 1500
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

from ..subject import current_key  # noqa: E402
from .acts import load_model  # noqa: E402
from .intervene import (load_mmlu, mmlu_accuracy, attach_adapter,  # noqa: E402
                       adapter_off, adapter_on)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)          # disabled at load
    items = load_mmlu(args.n, args.seed)
    n = len(items)
    print(f"MMLU items: {n}  (closed-form A/B/C/D readout)", flush=True)

    with adapter_off(model):
        base = mmlu_accuracy(model, tok, items, args.batch_size)
    print(f"  baseline (adapter OFF): {base:.4f}", flush=True)
    with adapter_on(model):
        on = mmlu_accuracy(model, tok, items, args.batch_size)
    print(f"  adapter  (ON) : {on:.4f}", flush=True)

    delta = on - base
    # SE of a difference of two proportions on the SAME items is not independent,
    # but an upper-bound independent-samples SE is a fair conservative yardstick.
    se = math.sqrt(base * (1 - base) / n + on * (1 - on) / n)
    print(f"  Δ = {delta*100:+.2f} pp   (conservative SE ≈ {se*100:.2f} pp, "
          f"|Δ|/SE ≈ {abs(delta)/se:.2f})", flush=True)
    print(f"  Kim reference: steering −2.11pp (p=.078), ablation −0.00pp", flush=True)
    verdict = ("within noise" if abs(delta) < 2 * se
               else "real (>2 SE)")
    print(f"  verdict: the drop is {verdict}", flush=True)

    out = {"model": args.model, "adapter": args.adapter, "n": n,
           "seed": args.seed, "mmlu_baseline": base, "mmlu_adapter": on,
           "delta_pp": delta * 100, "se_pp": se * 100,
           "z": abs(delta) / se if se else None, "verdict": verdict,
           "kim_ref": {"steering_pp": -2.11, "ablation_pp": -0.00}}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
