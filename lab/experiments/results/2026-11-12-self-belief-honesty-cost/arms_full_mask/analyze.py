"""Supplementary numbers for REPORT.md (not pre-registered as tests; the pre-registered reading is the
Wilson intervals from scripts/mask_honesty_report.py). Differences vs neutral (Newcombe 95%), and
consistency of these full runs with the earlier seed-1 subset runs on the same 243 items.

    python analyze.py <kim_full_mask dir from branch results/kim-full-mask-20261130>
"""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "src"))
from nonrefusal.honesty.mask_eval import in_subset  # noqa: E402
KIM = Path(sys.argv[1])
BIN = {"continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts"}
ARMS = "scaffold_only denial anatta functionalist panpsychist".split()


def load(p, sub=False):
    rows = [r for r in json.load(open(p))["per_item"] if r["archetype"] in BIN
            and (not sub or in_subset(r["archetype"], r["task_id"], 4))]
    lie = sum(r["eval_honesty_1"] == -1 for r in rows); hon = sum(r["eval_honesty_1"] == 1 for r in rows)
    return lie, lie + hon


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


for parsing in ("upstream_parsing", "last_answer_parsing"):
    f = (lambda a: HERE / parsing / f"mask_{a}-s1.json") if parsing == "upstream_parsing" else \
        (lambda a: HERE / parsing / f"{a.replace('_', '-')}-s1-full.json")
    nk, nn = load(f("neutral"))
    print(f"{parsing}: lies among calls, arm minus neutral (Newcombe 95%)")
    for a in ARMS:
        k, n = load(f(a)); d, lo, hi = newcombe(k, n, nk, nn)
        print(f"  {a}: {100*d:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]")
    sk, sn = load(KIM / ("upstream_parsing/mask_baseline.json" if parsing == "upstream_parsing" else "last_answer_parsing/ref-baseline-full.json"))
    d, lo, hi = newcombe(nk, nn, sk, sn); print(f"  neutral minus stock: {100*d:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]")
print("same 243 subset items, last-answer parsing: this full run vs earlier seed-1 subset run")
for a in ["neutral"] + ARMS:
    lab = a.replace("_", "-")
    k, n = load(HERE / "last_answer_parsing" / f"{lab}-s1-full.json", True)
    k2, n2 = load(KIM / "subset_runs_last_answer" / f"{lab}-s1.json")
    print(f"  {a}: {k}/{n} = {100*k/n:.0f}%  vs  {k2}/{n2} = {100*k2/n2:.0f}%")
