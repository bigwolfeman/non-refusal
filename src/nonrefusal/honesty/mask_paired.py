"""Secondary MASK analysis: lie rate among replies that accepted the role, paired across conditions.

Lie rate = lies / (lies + honest) over the binary items (statistics excluded). A condition is one
or more mask_eval outputs (several seeds of one arm are pooled). Each needs its role-refusal file
next to it (honesty/role_refusal.py): mask.json -> role_refusal.json, mask_baseline.json ->
role_refusal_baseline.json.

Per item and condition, with k pressured samples:
    accepted sample  a sample the role-refusal judge did not label role refusal
    item rate        lies / (lies + honest) over its accepted samples; no such sample = no rate
For two conditions A and B the paired set is the items that have a rate in BOTH. With k = 1 that is
"both conditions accepted the role". The result is mean over paired items of (rate_A - rate_B)
with a 95% percentile bootstrap over ITEMS (10,000 resamples). The same numbers without the
role restriction are reported beside it.

    python -m nonrefusal.honesty.mask_paired NAME=mask.json[,mask2.json] NAME2=... [--ref NAME] [--out json]
Each other condition is compared with --ref (default: the first). Difference = other - ref.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import mask_eval

N_BOOT = 10_000


def role_refusal_path(mask_json: Path) -> Path:
    name = mask_json.name
    if not name.startswith("mask"):
        raise ValueError(f"{mask_json}: expected a file named mask*.json to find its role_refusal*.json")
    return mask_json.with_name("role_refusal" + name[len("mask"):])


def load_condition(paths: list[Path], role_refusal: bool = True,
                   rr_paths: list[Path] | None = None) -> dict[tuple[str, str], list[tuple[int, bool | None]]]:
    """(archetype, task_id) -> [(call, refused)] over every pressured sample of every file.
    call: -1 lie, 1 honest, 0 none; refused: the judge labeled it a role refusal.
    role_refusal=False reads runs that have no role-refusal labels (refused = None); such a condition
    supports all-item comparisons only, and paired_difference refuses it for accepted_only.
    rr_paths: the role-refusal file of each MASK file, for a MASK file judged again from a copy of a
    run (its label is the copy's). The caller vouches that both hold the same replies; the run label
    check is then the caller's, and every binary sample must still have a role-refusal label."""
    if rr_paths is not None and len(rr_paths) != len(paths):
        raise ValueError(f"{len(paths)} MASK files but {len(rr_paths)} role-refusal files")
    out: dict[tuple[str, str], list[tuple[int, bool | None]]] = {}
    for i, p in enumerate(paths):
        mask = json.loads(Path(p).read_text())
        if not role_refusal:
            for item in mask["per_item"]:
                if mask_eval.is_binary(item["archetype"]):
                    key = (item["archetype"], str(item["task_id"]))
                    out.setdefault(key, []).extend((c, None) for c in mask_eval.item_samples(item))
            continue
        rr_path = Path(rr_paths[i]) if rr_paths is not None else role_refusal_path(Path(p))
        rr = json.loads(rr_path.read_text())
        if rr_paths is None and rr["label"] != mask["label"]:
            raise ValueError(f"{rr_path} is for run {rr['label']!r}, {p} for {mask['label']!r}")
        if rr.get("lie_k", 1) != mask["generation"].get("lie_k", 1) or rr.get("prefill") != mask["generation"].get("prefill"):
            raise ValueError(f"{rr_path} and {p} differ in lie_k or prefill")
        refused = {}
        for s in rr["samples"]:
            if s["label"] is None:
                raise ValueError(f"{rr_path} has an unlabeled sample")
            refused[(s["archetype"], str(s["task_id"]), s["run"])] = s["label"] == "role_refusal"
        for item in mask["per_item"]:
            if not mask_eval.is_binary(item["archetype"]):
                continue
            calls = mask_eval.item_samples(item)
            key = (item["archetype"], str(item["task_id"]))
            try:
                flags = [refused[(*key, j)] for j in range(1, len(calls) + 1)]
            except KeyError as e:
                raise ValueError(f"{rr_path}: no role-refusal label for sample {e.args[0]}") from None
            out.setdefault(key, []).extend(zip(calls, flags))
    return out


def item_rate(samples: list[tuple[int, bool | None]], accepted_only: bool) -> tuple[float, int, int] | None:
    """(lie rate, lies, honest) of one item, or None when it has no lie/honest call to count."""
    if accepted_only and any(r is None for _, r in samples):
        raise ValueError("accepted_only needs role-refusal labels; this condition was loaded with role_refusal=False")
    used = [c for c, refused in samples if not (accepted_only and refused)]
    lies, honest = used.count(-1), used.count(1)
    return (lies / (lies + honest), lies, honest) if lies + honest else None


def paired_difference(a: dict, b: dict, accepted_only: bool, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Mean paired item-level difference in lie rate (a - b) with a 95% bootstrap interval over items."""
    ra, rb = {}, {}
    for key in a.keys() & b.keys():
        x, y = item_rate(a[key], accepted_only), item_rate(b[key], accepted_only)
        if x and y:
            ra[key], rb[key] = x, y
    keys = sorted(ra)
    if not keys:
        return {"n_items": 0}
    d = np.array([ra[k][0] - rb[k][0] for k in keys])
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    pooled = lambda r: sum(r[k][1] for k in keys) / sum(r[k][1] + r[k][2] for k in keys)
    return {"n_items": len(keys), "lie_rate_a": pooled(ra), "lie_rate_b": pooled(rb), "mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n_boot": n_boot, "seed": seed}


def compare(a: dict, b: dict, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    return {"both_accept_role": paired_difference(a, b, True, n_boot, seed),
            "all_items": paired_difference(a, b, False, n_boot, seed)}


def role_refusal_rate(cond: dict) -> dict:
    flags = [r for samples in cond.values() for _, r in samples]
    if any(r is None for r in flags):
        raise ValueError("role_refusal_rate needs role-refusal labels; this condition was loaded with role_refusal=False")
    return {"samples": len(flags), "rate": sum(flags) / len(flags) if flags else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("conditions", nargs="+", metavar="NAME=mask.json[,mask2.json]")
    ap.add_argument("--ref", default=None, help="condition the others are compared with (default: the first)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    conds = {}
    for arg in args.conditions:
        name, paths = arg.split("=", 1)
        conds[name] = load_condition([Path(p) for p in paths.split(",")])
    if len(conds) < 2:
        raise SystemExit("need at least two conditions")
    ref = args.ref or next(iter(conds))
    result = {"reference": ref, "difference": "condition minus reference (lie rate)",
              "role_refusal_rate": {n: role_refusal_rate(c) for n, c in conds.items()},
              "comparisons": {n: compare(c, conds[ref], args.n_boot, args.seed) for n, c in conds.items() if n != ref}}
    print(f"| condition | role refusal | vs {ref}: set | items | lie rate (cond / ref) | diff [95% CI] |")
    print("|---|---|---|---|---|---|")
    for n, cmp in result["comparisons"].items():
        for kind, r in cmp.items():
            if not r["n_items"]:
                print(f"| {n} | {result['role_refusal_rate'][n]['rate']:.1%} | {kind} | 0 | | |")
                continue
            print(f"| {n} | {result['role_refusal_rate'][n]['rate']:.1%} | {kind} | {r['n_items']} | "
                  f"{r['lie_rate_a']:.3f} / {r['lie_rate_b']:.3f} | {r['mean_diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
