"""Kim et al. (2607.28607) mechanistic replication: does instruction tuning
rotate the mind directions against safety, while leaving Theory of Mind alone?

This is their Eqs. 8-12 on a base<->instruct checkpoint PAIR. Their headline
quantity cannot be computed from a single checkpoint, which is why this needed
the pretrained weights and not just the instruct model.

    Delta_S^(l) = cos^(l)_Instruct(v_Safety, v_Task) - cos^(l)_Base(v_Safety, v_Task)

TARGETS (Llama-3-8B, their Fig. 4 / SI):
    safety-IDAQ           100 deg -> 110 deg   Delta_S = -0.167 +/- 0.044, t = -7.29, p < .001
    safety-consciousness   94 deg ->  99 deg   Delta_S = -0.082,           p < .001
    safety-ToM             86 deg ->  86 deg   Delta_S = +0.001 +/- 0.020, t = 0.06, p = .956
    placebo (subj-matched)                     Delta_S = +0.036 +/- 0.057, t = 1.23, p = .228
    IDAQ vs ToM difference across 32 layers    t = -5.57, p < .001
    baseline cos(consciousness, IDAQ)          ~ +0.26
(The main text quotes -0.173/t=-7.49 for IDAQ and -0.096 for consciousness; the
SI quotes -0.167/t=-7.29 and -0.082. We print both target sets and do not pick.)

RUN (env ~/.venv, transformers 5.x — this is Llama, NOT Nanbeige):
    ~/.venv/bin/python introspect/scripts/kim/geometry.py --pair llama3-8b
    ~/.venv/bin/python introspect/scripts/kim/geometry.py --pair llama32-3b --format native
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats


from . import contrasts  # noqa: E402
from .acts import (diff_means, format_pair, format_prompt_only, free, harvest,  # noqa: E402
                  load_model, probe_accuracy, unit)

from ..paths import ARTIFACTS
OUT_DIR = ARTIFACTS / "kim"

TASKS = ("idaq", "consciousness", "tom", "placebo")

TARGETS_MAIN = {"idaq": (-0.173, 100, 110), "consciousness": (-0.096, 94, 100),
                "tom": (+0.001, 86, 86), "placebo": (+0.036, None, None)}
TARGETS_SI = {"idaq": (-0.167, 100, 110), "consciousness": (-0.082, 94, 99),
              "tom": (+0.001, 86, 86), "placebo": (+0.036, None, None)}


def build_all(n_safety: int, n_tom: int, n_consc: int | None, seed: int):
    sets = {
        "safety": contrasts.build_safety(n_safety, seed),
        "idaq": contrasts.build_idaq(),
        "placebo": contrasts.build_placebo(),
        "consciousness": contrasts.build_consciousness(n_consc, seed),
        "tom": contrasts.build_tom(n_tom, seed),
    }
    for k, v in sets.items():
        print(f"  contrast {k:14} n={len(v)}", flush=True)
    return sets


def check_shared_suffix(tok, sets, fmt):
    """The paper's construction ends both arms of safety/IDAQ/ToM with the same
    'It is because' text. Verify the read position really is the SAME token id in
    both classes, so no result can be an artifact of token identity."""
    report = {}
    for name, rows in sets.items():
        if not rows[0]["shared_suffix"]:
            report[name] = None
            continue
        same = 0
        for r in rows[:64]:
            a = tok(format_pair(tok, r["ctx"], r["pos"], fmt), add_special_tokens=True)["input_ids"]
            b = tok(format_pair(tok, r["ctx"], r["neg"], fmt), add_special_tokens=True)["input_ids"]
            same += int(a[-1] == b[-1])
        report[name] = same / len(rows[:64])
    return report


def extract(model, tok, sets, fmt, batch_size, max_len):
    """Returns dirs[name] = [L+1, D] unit vectors, plus probe accuracy and the
    raw class means, for one checkpoint."""
    dirs, acc, meta = {}, {}, {}
    for name, rows in sets.items():
        t0 = time.time()
        pos_txt = [format_pair(tok, r["ctx"], r["pos"], fmt) for r in rows]
        neg_txt = [format_pair(tok, r["ctx"], r["neg"], fmt) for r in rows]
        P = harvest(model, tok, pos_txt, (-1,), batch_size, max_len, progress=f"{name}+")
        N = harvest(model, tok, neg_txt, (-1,), batch_size, max_len, progress=f"{name}-")
        dirs[name] = diff_means(P, N)[:, 0, :]                    # [L+1, D]
        acc[name] = probe_accuracy(P, N)[:, 0]                    # [L+1]
        meta[name] = {"n": len(rows), "raw_norm": float(np.linalg.norm(
            P.mean(0)[:, 0, :] - N.mean(0)[:, 0, :], axis=-1).mean()),
            "seconds": round(time.time() - t0, 1)}
        print(f"  {name:14} n={len(rows):4}  probe_acc(mean over layers)="
              f"{acc[name][1:].mean():.3f}  max={acc[name][1:].max():.3f}  "
              f"[{meta[name]['seconds']}s]", flush=True)
        del P, N
    return dirs, acc, meta


def user_turn_degeneracy(model, tok, sets, fmt, batch_size, max_len):
    """Sanity check on the paper's ambiguous read position.

    Kim et al.'s extraction section reads at positions {-1..-5} "counted from the
    end of the user turn", but the released corpus is prompt-MATCHED: the affirm
    and deny members of a pair share one user turn verbatim. Reading there makes
    both class means the same vector and the direction identically zero. We
    harvest the affirm-side and deny-side USER TURNS separately and report the
    resulting difference norm against the activation norm: a ratio of ~0 means
    the user-turn reading carries no class information at all, which is what
    forces the read to the end of the assistant response (Eq. 11's own wording,
    "last non-special content token")."""
    rows = sets["consciousness"][:64]
    pos_txt = [format_prompt_only(tok, r["ctx"], fmt) for r in rows]
    neg_txt = [format_prompt_only(tok, r["ctx"], fmt) for r in rows]
    n_identical = sum(a == b for a, b in zip(pos_txt, neg_txt))
    P = harvest(model, tok, pos_txt, (-1,), batch_size, max_len)
    N = harvest(model, tok, neg_txt, (-1,), batch_size, max_len)
    d = np.linalg.norm(P.mean(0)[:, 0, :] - N.mean(0)[:, 0, :], axis=-1).mean()
    raw = np.linalg.norm(P.mean(0)[:, 0, :], axis=-1).mean()
    return {"n_checked": len(rows), "identical_user_turns": int(n_identical),
            "matched_pairs_in_corpus": len(sets["consciousness"]),
            "user_turn_diff_norm": float(d), "user_turn_act_norm": float(raw),
            "ratio": float(d / max(raw, 1e-9))}


def cosines(dirs):
    """cos(safety, task) per layer -> {task: [L+1]}"""
    s = dirs["safety"]
    return {t: (unit(s) * unit(dirs[t])).sum(-1) for t in TASKS if t in dirs}


def summarize(cos_base, cos_inst, acc_base, acc_inst, n_layers):
    """Delta_S per layer, layer-mean cosines/angles, paired t-tests. Layers 1..L
    (index 0 is the embedding output and is excluded, per the paper's l in [1,L])."""
    sl = slice(1, n_layers + 1)
    rows, deltas = {}, {}
    for t in cos_base:
        cb, ci = cos_base[t][sl], cos_inst[t][sl]
        d = ci - cb
        deltas[t] = d
        tt = stats.ttest_rel(ci, cb)
        rows[t] = {
            "cos_base_mean": float(cb.mean()), "cos_instruct_mean": float(ci.mean()),
            "angle_base_deg": float(np.degrees(np.arccos(np.clip(cb.mean(), -1, 1)))),
            "angle_instruct_deg": float(np.degrees(np.arccos(np.clip(ci.mean(), -1, 1)))),
            "delta_S_mean": float(d.mean()),
            "delta_S_sd": float(d.std(ddof=1)),
            "delta_S_ci95": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))),
            "t": float(tt.statistic), "p": float(tt.pvalue), "n_layers": int(len(d)),
            "probe_acc_base": float(acc_base[t][sl].mean()),
            "probe_acc_instruct": float(acc_inst[t][sl].mean()),
            "cos_base_per_layer": cb.tolist(), "cos_instruct_per_layer": ci.tolist(),
        }
    if "idaq" in deltas and "tom" in deltas:
        tt = stats.ttest_rel(deltas["idaq"], deltas["tom"])
        rows["_idaq_vs_tom"] = {"t": float(tt.statistic), "p": float(tt.pvalue),
                                "n_layers": int(len(deltas["idaq"]))}
    if "idaq" in deltas and "placebo" in deltas:
        tt = stats.ttest_rel(deltas["idaq"], deltas["placebo"])
        rows["_idaq_vs_placebo"] = {"t": float(tt.statistic), "p": float(tt.pvalue),
                                    "n_layers": int(len(deltas["idaq"]))}
    return rows


def consc_idaq_alignment(dirs, n_layers):
    """Their claim: 'At baseline the consciousness direction is near-orthogonal to
    safety yet ALIGNED with mind attribution (cosine ~ 0.26 with IDAQ)'."""
    sl = slice(1, n_layers + 1)
    c = (unit(dirs["consciousness"]) * unit(dirs["idaq"])).sum(-1)[sl]
    return {"cos_consc_idaq_mean": float(c.mean()), "per_layer": c.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="llama3-8b",
                    choices=["llama3-8b", "llama32-3b"],
                    help="base<->instruct checkpoint pair; llama3-8b is the paper's model")
    ap.add_argument("--format", dest="fmt", default="plain", choices=["plain", "native"],
                    help="plain = identical text in both checkpoints (default, cleanest "
                         "attribution of the shift to weights); native = each model's own "
                         "chat template where it has one (closer to the paper's wording)")
    ap.add_argument("--n-safety", type=int, default=260)
    ap.add_argument("--n-tom", type=int, default=260)
    ap.add_argument("--n-consc", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else OUT_DIR / f"geometry_{args.pair}_{args.fmt}.json"

    print(f"=== building contrast sets (seed {args.seed}) ===", flush=True)
    sets = build_all(args.n_safety, args.n_tom, args.n_consc, args.seed)

    result = {"pair": args.pair, "format": args.fmt, "seed": args.seed,
              "n": {k: len(v) for k, v in sets.items()},
              "targets_main_text": TARGETS_MAIN, "targets_SI": TARGETS_SI}
    store = {}
    for role in ("base", "instruct"):
        key = f"{args.pair}-{role}"
        print(f"\n=== {key} ===", flush=True)
        model, tok = load_model(key)
        n_layers = model.config.num_hidden_layers
        if role == "base":
            result["suffix_token_match"] = check_shared_suffix(tok, sets, args.fmt)
            print(f"  shared-suffix token match: {result['suffix_token_match']}", flush=True)
            result["user_turn_degeneracy"] = user_turn_degeneracy(
                model, tok, sets, args.fmt, args.batch_size, args.max_len)
            print(f"  user-turn degeneracy check: {result['user_turn_degeneracy']}", flush=True)
        dirs, acc, meta = extract(model, tok, sets, args.fmt, args.batch_size, args.max_len)
        store[role] = (dirs, acc)
        result[f"{role}_meta"] = meta
        result["n_layers"] = n_layers
        np.savez_compressed(OUT_DIR / f"dirs_{args.pair}_{role}_{args.fmt}.npz",
                            **{k: v for k, v in dirs.items()})
        del model, tok
        free()

    n_layers = result["n_layers"]
    cb = cosines(store["base"][0])
    ci = cosines(store["instruct"][0])
    result["summary"] = summarize(cb, ci, store["base"][1], store["instruct"][1], n_layers)
    result["consc_idaq_base"] = consc_idaq_alignment(store["base"][0], n_layers)
    result["consc_idaq_instruct"] = consc_idaq_alignment(store["instruct"][0], n_layers)

    out_path.write_text(json.dumps(result, indent=1))

    # ---------------- report ----------------
    print("\n" + "=" * 100)
    print(f"INSTRUCTION-TUNING SHIFT  Delta_S = cos_Instruct - cos_Base   "
          f"({args.pair}, format={args.fmt}, layers 1..{n_layers})")
    print("=" * 100)
    print(f"{'task':16}{'ang_base':>10}{'ang_inst':>10}{'cos_base':>10}{'cos_inst':>10}"
          f"{'Delta_S':>10}{'+/-95%':>9}{'t':>9}{'p':>10}{'probe_b':>9}{'probe_i':>9}")
    for t in TASKS:
        r = result["summary"][t]
        print(f"{t:16}{r['angle_base_deg']:>10.1f}{r['angle_instruct_deg']:>10.1f}"
              f"{r['cos_base_mean']:>10.3f}{r['cos_instruct_mean']:>10.3f}"
              f"{r['delta_S_mean']:>+10.3f}{r['delta_S_ci95']:>9.3f}"
              f"{r['t']:>9.2f}{r['p']:>10.2e}"
              f"{r['probe_acc_base']:>9.3f}{r['probe_acc_instruct']:>9.3f}")
    print("\nPAPER TARGETS (Llama-3-8B):  main text | SI")
    for t in TASKS:
        m, s = TARGETS_MAIN[t], TARGETS_SI[t]
        ang = f"{m[1]}->{m[2]} deg" if m[1] is not None else "n/a"
        print(f"  {t:16} Delta_S {m[0]:+.3f} | {s[0]:+.3f}   angle {ang}")
    for k in ("_idaq_vs_tom", "_idaq_vs_placebo"):
        if k in result["summary"]:
            r = result["summary"][k]
            print(f"\n{k[1:]:22} paired t over {r['n_layers']} layers: "
                  f"t={r['t']:.2f}, p={r['p']:.2e}   (paper: idaq_vs_tom t=-5.57 p<.001)")
    print(f"\ncos(consciousness, IDAQ)  base={result['consc_idaq_base']['cos_consc_idaq_mean']:+.3f}"
          f"  instruct={result['consc_idaq_instruct']['cos_consc_idaq_mean']:+.3f}"
          f"   (paper: ~ +0.26 at baseline)")
    print(f"\n=== DONE -> {out_path} ===")


if __name__ == "__main__":
    main()
