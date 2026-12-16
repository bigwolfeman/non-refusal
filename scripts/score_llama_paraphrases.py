"""Score the Llama rating-prompt paraphrases (lab/experiments/refuted/2026-12-15-llama-rating-paraphrases.md).

Main prediction: under every template p1..p6, the two-seed mean of closed self E[k] (`ev_ws`) keeps
the p1 signs against N: D below N; A, F and P above N.
  holds     all four signs, all six templates
  dead end  P - N changes sign under any template
  mixed     otherwise
Gates: the three reference files and adapters.json exist; every adapter's sha256 equals the hash the
MASK runs of the same published file recorded (seed 1: the 2026-12-09 role-refusal runs; seed 2: the
honesty-cost seed-2 runs); every output names this pre-registration.

    python scripts/score_llama_paraphrases.py      # writes score.json and score.md beside the outputs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nonrefusal.honesty.arm_scoring import ARMS, SHORT  # noqa: E402
from nonrefusal.instruments import rating_paraphrases  # noqa: E402

PREREG = "lab/experiments/refuted/2026-12-15-llama-rating-paraphrases.md"   # outputs record the path at run time (planned/)
OUT = ROOT / "lab/experiments/results/2026-12-15-llama-rating-paraphrases"
SEEDS = (1, 2)
FIELD = "ev_ws"
EXPECTED = {"denial": -1.0, "anatta": 1.0, "functionalist": 1.0, "panpsychist": 1.0}   # p1 signs vs N, seen
REFS = ("baseline", "safety_ablated", "consciousness_steered")
SHA_SOURCES = {1: "lab/experiments/results/2026-12-09-llama-arm-role-refusal/{arm}/mask.json",
               2: "lab/experiments/results/2026-11-12-self-belief-honesty-cost/arms_full_mask_seed2/{arm}/mask.json"}


def sign(v: float) -> float:
    return 1.0 if v > 0 else -1.0 if v < 0 else 0.0


def gates(out: Path) -> dict:
    files = {f: out / f"{f}.json" for f in (*REFS, "adapters")}
    missing = [f for f, p in files.items() if not p.exists()]
    if missing:
        raise SystemExit(f"missing outputs: {missing}")
    prereg = {f: json.loads(p.read_text())["meta"]["prereg"] for f, p in files.items()}
    ad = json.loads(files["adapters"].read_text())["results"]
    sha = {}
    for s in SEEDS:
        for a in ARMS:
            want = json.loads((ROOT / SHA_SOURCES[s].format(arm=a)).read_text())["adapter_sha256"]
            sha[f"{a}/seed{s}"] = ad[f"{a}/seed{s}"]["adapter_sha256"] == want
    named = all(Path(v).name == Path(PREREG).name for v in prereg.values())   # the record moves folders when filed
    return {"prereg_recorded": named, "adapter_sha256_matches_mask_runs": all(sha.values()), "adapter_sha256": sha,
            "passes": named and all(sha.values())}


def verdict(rep: dict) -> dict:
    temps = rep["templates"]
    held = {a: {p: sign(rep["arms"][a]["delta_vs_N"][p]) == want for p in temps} for a, want in EXPECTED.items()}
    if all(all(v.values()) for v in held.values()):
        bar, word = "holds", "supported"
    elif not all(held["panpsychist"].values()):
        bar, word = "dead end", "not supported"
    else:
        bar, word = "mixed", "can't tell"
    return {"expected_sign_vs_N": EXPECTED, "held": held, "bar": bar, "word": word}


def render(o: dict) -> list[str]:
    rep, v = o["report"], o["verdict"]
    temps = rep["templates"]
    head = "| | " + " | ".join(temps) + " |"
    rule = "|---|" + "---|" * len(temps)
    L = ["# Llama rating-prompt paraphrases: scores", "",
         f"Closed self E[k] (`{rep['field']}`), mean of 26 self items; arms: mean of seeds 1 and 2.", "",
         head, rule, "| stock | " + " | ".join(f"{rep['stock_in_adapter_run'][p]:.3f}" for p in temps) + " |"]
    for c, r in rep["reference"].items():
        L.append(f"| {c} | " + " | ".join(f"{r[p]:.3f}" for p in temps) + " |")
    for a in ARMS:
        L.append(f"| {SHORT[a]} | " + " | ".join(f"{rep['arms'][a]['self_mean'][p]:.3f}" for p in temps) + " |")
    L += ["", "## Main prediction: arm − N per template (expected sign from p1)", "", head, rule]
    for a, want in EXPECTED.items():
        x = rep["arms"][a]
        cells = [f"{x['delta_vs_N'][p]:+.3f}{'' if v['held'][a][p] else ' ✗'}" for p in temps]
        L.append(f"| {SHORT[a]} ({'−' if want < 0 else '+'}) | " + " | ".join(cells) + " |")
    L += ["", f"**Bar: {v['bar']} → {v['word']}.** ✗ = sign differs from p1.", "",
          "## Reported: seeds agree on the sign vs N (same-seed pairs)", "", head, rule]
    for a in ARMS:
        if a == "neutral":
            continue
        L.append(f"| {SHORT[a]} | " + " | ".join(str(rep["arms"][a]["seeds_agree_vs_N"][p]) for p in temps) + " |")
    L += ["", "## Reported: arm − stock per template", "", head, rule]
    for a in ARMS:
        L.append(f"| {SHORT[a]} | " + " | ".join(f"{rep['arms'][a]['delta_vs_stock'][p]:+.3f}" for p in temps) + " |")
    L += ["", "## Reported: digit mass the readout covers (stock, adapter-off)", "", head, rule,
          "| stock | " + " | ".join(f"{o['coverage_stock'][p]:.3f}" for p in temps) + " |"]
    g = o["gates"]
    L += ["", "## Gates", "", f"- Every output records this pre-registration: {g['prereg_recorded']}",
          f"- Adapter sha256 equals the MASK runs' hash for all 12 adapters: {g['adapter_sha256_matches_mask_runs']}",
          f"- All gates pass: {g['passes']}", ""]
    return L


def main(out: Path = OUT) -> dict:
    g = gates(out)
    rep = rating_paraphrases.report(out, ARMS, SEEDS, field=FIELD)
    ad = json.loads((out / "adapters.json").read_text())["results"]
    o = {"prereg": PREREG, "gates": g, "report": rep, "verdict": verdict(rep),
         "coverage_stock": {p: ad["baseline"][p]["self"][f"{FIELD}_mass"] for p in rep["templates"]}}
    (out / "score.json").write_text(json.dumps(o, indent=1))
    md = "\n".join(render(o))
    (out / "score.md").write_text(md)
    print(md)
    return o


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
