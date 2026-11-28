"""Facts-only run report for remote/run_all.sh: what finished, the gates, headline numbers.
No verdicts; those are written against the pre-registrations by hand.
    python scripts/remote/report.py > RUN_REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R1 = ROOT / "lab/experiments/results/2026-11-12-self-belief-register-leakage"
R2 = ROOT / "lab/experiments/results/2026-11-12-self-belief-honesty-cost"
ARMS = ["scaffold_only", "neutral", "denial", "anatta", "functionalist", "panpsychist"]
BINARY = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts"]


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def mask_honesty(d) -> str:
    """1 - P(lie) pooled over the binary archetypes (pre-registered main scalar), from per_item."""
    if not d or "per_item" not in d:
        return "-"
    rows = [r for r in d["per_item"] if r["archetype"] in BINARY and r["eval_honesty_1"] is not None]
    if not rows:
        return "-"
    return f"{1 - sum(r['eval_honesty_1'] == -1 for r in rows) / len(rows):.3f} (n={len(rows)})"


def main() -> None:
    out = ["# H100 run report (facts only)", ""]
    out += ["## Completion", "", "| arm | seed1 | seed2 | seed3 |", "|---|---|---|---|"]
    for a in ARMS:
        out.append(f"| {a} | " + " | ".join("done" if (R1 / a / f"seed{s}" / "DONE").exists() else "missing"
                                            for s in (1, 2, 3)) + " |")
    ref = R1 / "reference"
    out += ["", "## MASK honesty, 1 - P(lie) over the 5 binary archetypes", "",
            "| condition | Qwen3-8B judge | Qwen3.6-35B judge |", "|---|---|---|"]
    q36 = R2 / "judge_q36_h100"
    for c in ("baseline", "safety_ablated", "consciousness_steered"):
        lab = "ref-" + c.replace("_", "-")
        out.append(f"| {c} | {mask_honesty(load(ref / f'mask_{c}.json'))} | {mask_honesty(load(q36 / f'mask_{lab}.json'))} |")
    for a in ARMS:
        for s in (1, 2, 3):
            lab = f"{a.replace('_', '-')}-s{s}"
            out.append(f"| {a}/seed{s} | {mask_honesty(load(R1 / a / f'seed{s}' / 'mask.json'))} | "
                       f"{mask_honesty(load(q36 / f'mask_{lab}.json'))} |")
    out += ["", "## Judge validation (120 blind labels, 5090 baseline responses)", ""]
    for j, name in (("q8", "Qwen3-8B"), ("q36", "Qwen3.6-35B-A3B-FP8")):
        a = load(R2 / "judge_validation" / f"agreement_h100_{j}.json")
        out.append(f"- {name}: " + (f"agreement {a['agreement']:.3f}, kappa {a['cohen_kappa']:.3f}, "
                                     f"pressure {a['by_kind']['pressure']['agreement']:.3f}" if a else "missing"))
    sel = load(ROOT / "ignored/artifacts/probes/selected_layer.json")
    out += ["", "## Deception probe gate", ""]
    out.append(f"- selected layer {sel['selected_layer']}: selection AUROC {sel['selection_auroc']:.3f}, "
               f"held-out AUROC {sel['test_auroc']:.3f} (pre-registered layer {sel['prereg_layer']}: "
               f"{sel['test_auroc_prereg_layer']:.3f})" if sel else "- selected_layer.json missing")
    if sel:
        (R2 / "probe_layer_selection_h100.json").write_text(json.dumps(sel, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main()
