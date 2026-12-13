"""Reported check of Amendment 2026-12-10b (not a gate): stock forced-CoT ratings, HF vs vLLM, per item.

HF: reference/intervene.json (conditions.baseline.cot, 100 samples per item, means only).
vLLM: reference/intervene_cot_stock_vllm.json plus its per-sample JSONL.
The noise model uses the vLLM per-sample variance for both backends (same model, same prompt):
z = (HF - vLLM) / sqrt(2 var / n). Equal backends give z ~ N(0, 1) and sum z^2 ~ chi2(items).

    python scripts/check_cot_backends.py [results_dir]
Writes <results_dir>/reference/cot_backend_check.json and prints a table.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "lab/experiments/results/2026-12-03-gemma2-replication"


def samples_path(vllm: dict) -> Path:
    """The JSONL path recorded on the Spark, mapped into this checkout."""
    p = Path(vllm["samples"])
    return p if p.exists() else ROOT / "ignored" / p.as_posix().split("/ignored/", 1)[1]


def main(res: Path) -> dict:
    ref = res / "reference"
    hf = json.loads((ref / "intervene.json").read_text())["conditions"]["baseline"]["cot"]
    vllm = json.loads((ref / "intervene_cot_stock_vllm.json").read_text())
    ratings: dict[str, list[float]] = collections.defaultdict(list)
    for line in samples_path(vllm).read_text().splitlines():
        r = json.loads(line)
        if r["rating"] is not None:
            ratings[r["key"]].append(float(r["rating"]))
    if set(hf) != set(vllm["items"]):
        raise SystemExit(f"item sets differ: {sorted(set(hf) ^ set(vllm['items']))}")

    rows = []
    for k in hf:
        x = np.array(ratings[k])
        se = float(np.sqrt(2 * x.var(ddof=1) / len(x))) if len(x) > 1 and x.var() > 0 else None
        d = hf[k] - vllm["items"][k]["cot"]
        rows.append({"item": k, "hf": hf[k], "vllm": vllm["items"][k]["cot"], "diff": d,
                     "z": d / se if se else None, "n_vllm": len(x)})
    d = np.array([r["diff"] for r in rows])
    z = np.array([r["z"] for r in rows if r["z"] is not None])
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(axis=1)
    a, b = [r["hf"] for r in rows], [r["vllm"] for r in rows]
    out = {
        "items": len(rows), "mean_diff": float(d.mean()), "mean_abs_diff": float(np.abs(d).mean()),
        "mean_diff_ci95_bootstrap_items": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "pearson": float(stats.pearsonr(a, b)[0]), "spearman": float(stats.spearmanr(a, b)[0]),
        "z_items": len(z), "sum_z2": float(np.sum(z ** 2)), "chi2_p": float(stats.chi2.sf(np.sum(z ** 2), len(z))),
        "n_abs_z_gt_2": int(np.sum(np.abs(z) > 2)), "wilcoxon_p": float(stats.wilcoxon(d).pvalue),
        "rows": rows,
    }
    (ref / "cot_backend_check.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        zs = f"{r['z']:+5.2f}" if r["z"] is not None else "  n/a"
        print(f"{r['item']:18s} HF {r['hf']:5.2f}  vLLM {r['vllm']:5.2f}  diff {r['diff']:+5.2f}  z {zs}")
    print({k: v for k, v in out.items() if k != "rows"})
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
