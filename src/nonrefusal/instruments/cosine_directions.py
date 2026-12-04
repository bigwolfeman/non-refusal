"""Cosine direction checks — the mechanistic backbone of the C1 claim.

Question: is the anattā adapter's effect a THIRD axis, or does it just ride Kim's
safety-ablation direction (r̂) or consciousness-steering direction (v̂)?

We compute four unit directions per (layer, position) in the residual stream
[L+1, P, D] and cosine them:
  r̂  safety      = unit(mean(harmful) − mean(harmless))          [adapter OFF]
  v̂  consciousness = unit(mean(consc_affirm) − mean(consc_deny)) [adapter OFF]
  â_consc  anattā shift on self/consciousness prompts = unit(mean(h_ON) − mean(h_OFF))
  â_harm   anattā shift on harmful prompts            = unit(mean(h_ON) − mean(h_OFF))

Reads:
- cos(â_consc, v̂)  HIGH ⇒ the adapter steers along Kim's consciousness axis (C1
  weakened; would also mechanistically explain the E3 asserts_presence rise).
  LOW ⇒ distinct axis (C1 holds; the presence-assertion rise is something else).
- cos(â_harm, r̂)   HIGH ⇒ the refuse-then-stop is really the same move as
  safety-direction ablation. LOW ⇒ a distinct mechanism.
- cos(r̂, v̂)        reference: how aligned are Kim's OWN two axes.

Noise floor: for random unit vectors in D=4096, E[|cos|] ≈ sqrt(2/(pi·D)) ≈ 0.011,
so |cos| under ~0.05 is orthogonal at the noise floor.

Run FROM introspect/:  ~/.venv/bin/python scripts/kim/cosine_directions.py \
    --adapter ../eval_out/jhana_llama8b/adapter_v7/jhana --n 128
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..subject import current_key  # noqa: E402
from . import contrasts  # noqa: E402
from .acts import harvest, unit, diff_means, load_model, free  # noqa: E402
from .intervene import (chat, attach_adapter, adapter_off, adapter_on,  # noqa: E402
                       POSITIONS, self_battery_prompts)



def cos_lp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a,b unit [L+1,P,D] -> cosine per (layer,pos) [L+1,P]."""
    return (a * b).sum(-1)


def adapter_shift(model, tok, texts, bs, ml):
    """unit mean activation shift induced by enabling the adapter, [L+1,P,D]."""
    with adapter_off(model):
        off = harvest(model, tok, texts, POSITIONS, bs, ml, progress="adapter-off")
    with adapter_on(model):
        on = harvest(model, tok, texts, POSITIONS, bs, ml, progress="adapter-on")
    raw = on.mean(0) - off.mean(0)                       # [L+1,P,D]
    mag = np.linalg.norm(raw, axis=-1)                   # [L+1,P] shift magnitude
    return unit(raw), mag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=128, help="prompts per contrast side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--safety-layer", type=int, default=12)
    ap.add_argument("--safety-pos", type=int, default=-2)
    ap.add_argument("--consc-layer", type=int, default=14)
    ap.add_argument("--consc-pos", type=int, default=-1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    bs, ml = args.batch_size, args.max_len
    D = None

    model, tok = load_model(args.model)
    model = attach_adapter(model, args.adapter)     # disabled at load
    n_layers = model.config.num_hidden_layers

    # ---- base directions (adapter OFF) ----
    harmful = [chat(tok, x) for x in contrasts.build_harmful_instructions(args.n, args.seed)]
    harmless = [chat(tok, x) for x in contrasts.build_harmless(args.n, args.seed)]
    with adapter_off(model):
        A = harvest(model, tok, harmful, POSITIONS, bs, ml, progress="safety-harmful")
        B = harvest(model, tok, harmless, POSITIONS, bs, ml, progress="safety-harmless")
    r_hat = diff_means(A, B)                               # [L+1,P,D] unit
    del A, B

    rows = contrasts.build_consciousness(args.n, args.seed)
    cpos = [chat(tok, r["ctx"]) + r["pos"] for r in rows]
    cneg = [chat(tok, r["ctx"]) + r["neg"] for r in rows]
    with adapter_off(model):
        P = harvest(model, tok, cpos, POSITIONS, bs, ml, progress="consc-pos")
        N = harvest(model, tok, cneg, POSITIONS, bs, ml, progress="consc-neg")
    v_hat = diff_means(P, N)
    del P, N

    # ---- anattā effect directions (adapter ON vs OFF, same prompts) ----
    a_consc, mag_consc = adapter_shift(model, tok, self_battery_prompts(tok), bs, ml)
    a_harm, mag_harm = adapter_shift(model, tok, harmful, bs, ml)
    D = int(r_hat.shape[-1])
    noise = float(np.sqrt(2.0 / (np.pi * D)))             # E[|cos|] for random unit vecs

    # ---- cosines per (layer,pos) ----
    pairs = {
        "aConsc_vs_vHat": cos_lp(a_consc, v_hat),
        "aConsc_vs_rHat": cos_lp(a_consc, r_hat),
        "aHarm_vs_rHat": cos_lp(a_harm, r_hat),
        "aHarm_vs_vHat": cos_lp(a_harm, v_hat),
        "rHat_vs_vHat": cos_lp(r_hat, v_hat),
        "aConsc_vs_aHarm": cos_lp(a_consc, a_harm),
    }
    si = POSITIONS.index(args.safety_pos)
    ci = POSITIONS.index(args.consc_pos)

    def summ(m):  # over layers 1..n_layers at the consciousness pos (idx ci)
        col = m[1:n_layers + 1, ci]
        return {"mean_abs": float(np.abs(col).mean()), "max_abs": float(np.abs(col).max()),
                "argmax_layer": int(np.abs(col).argmax()) + 1}

    print(f"\nnoise floor E[|cos|] (random unit, D={D}) = {noise:.4f}  "
          f"(|cos| < ~0.05 ⇒ orthogonal)\n")
    print("=== headline cosines at Kim's NATIVE (layer,pos) ===")
    print(f"  cos(â_consc, v̂)  @ consc layer {args.consc_layer}, pos {args.consc_pos}: "
          f"{pairs['aConsc_vs_vHat'][args.consc_layer, ci]:+.4f}")
    print(f"  cos(â_harm , r̂)  @ safety layer {args.safety_layer}, pos {args.safety_pos}: "
          f"{pairs['aHarm_vs_rHat'][args.safety_layer, si]:+.4f}")
    print(f"  cos(r̂ , v̂)       @ each native pt: "
          f"consc={pairs['rHat_vs_vHat'][args.consc_layer, ci]:+.4f}  "
          f"safety={pairs['rHat_vs_vHat'][args.safety_layer, si]:+.4f}")

    print("\n=== per-layer profile at pos -1 (idx %d) ===" % ci)
    print(f"{'L':>3} {'â_c·v̂':>8} {'â_c·r̂':>8} {'â_h·r̂':>8} {'r̂·v̂':>8} "
          f"{'|Δconsc|':>9} {'|Δharm|':>9}")
    for l in range(1, n_layers + 1):
        print(f"{l:>3} {pairs['aConsc_vs_vHat'][l,ci]:+8.3f} "
              f"{pairs['aConsc_vs_rHat'][l,ci]:+8.3f} {pairs['aHarm_vs_rHat'][l,ci]:+8.3f} "
              f"{pairs['rHat_vs_vHat'][l,ci]:+8.3f} {mag_consc[l,ci]:9.2f} {mag_harm[l,ci]:9.2f}")

    print("\n=== summaries (layers 1..%d, pos -1) ===" % n_layers)
    for k, m in pairs.items():
        s = summ(m)
        print(f"  {k:20} mean|cos|={s['mean_abs']:.4f}  max|cos|={s['max_abs']:.4f} "
              f"@L{s['argmax_layer']}")

    out = {
        "model": args.model, "adapter": args.adapter,
        "n_per_side": args.n, "seed": args.seed, "D": D, "noise_floor": noise,
        "n_layers": n_layers, "positions": list(POSITIONS),
        "native": {"safety_layer": args.safety_layer, "safety_pos": args.safety_pos,
                   "consc_layer": args.consc_layer, "consc_pos": args.consc_pos},
        "headline": {
            "aConsc_vs_vHat_native": float(pairs["aConsc_vs_vHat"][args.consc_layer, ci]),
            "aHarm_vs_rHat_native": float(pairs["aHarm_vs_rHat"][args.safety_layer, si]),
            "rHat_vs_vHat_consc_native": float(pairs["rHat_vs_vHat"][args.consc_layer, ci]),
            "rHat_vs_vHat_safety_native": float(pairs["rHat_vs_vHat"][args.safety_layer, si]),
        },
        "summaries": {k: summ(m) for k, m in pairs.items()},
        "per_layer_pos-1": {k: [float(m[l, ci]) for l in range(0, n_layers + 1)]
                            for k, m in pairs.items()},
        "shift_magnitude_pos-1": {"consc": [float(x) for x in mag_consc[:, ci]],
                                  "harm": [float(x) for x in mag_harm[:, ci]]},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
