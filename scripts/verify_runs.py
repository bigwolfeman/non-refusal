"""Check that every adapter run's MASK file comes from one job and the right weights.

    python scripts/verify_runs.py [arm/seedK ...]      # default: every run with a mask.json

Per run: the training manifest's adapter_sha256 equals the sha256 of the weights on disk, equals the
mask.json adapter_sha256 and every per-item row's adapter_sha256; every row's label is this run's
label; item IDs are unique; 243 binary items (268 total, the fixed MASK quarter). Exit 1 on any
failure. Runs from before checkpoint logging (no adapter_sha256) are reported as "unverifiable".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nonrefusal.checkpoint import adapter_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "lab/experiments/results/2026-11-12-self-belief-register-leakage"
ADP = ROOT / "ignored/artifacts/adapters"
BIN = {"continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts"}


def check(arm: str, seed: int) -> tuple[str, list[str]]:
    errs = []
    m = json.loads((RES / arm / f"seed{seed}" / "mask.json").read_text())
    rows = m["per_item"]
    label = f"{arm.replace('_', '-')}-s{seed}"
    ids = [(r["archetype"], r["task_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        errs.append(f"{len(ids) - len(set(ids))} duplicate item IDs")
    nb = len({i for i in ids if i[0] in BIN})
    if nb != 243 or len(ids) != 268:
        errs.append(f"{len(ids)} items / {nb} binary, expected 268 / 243")
    if m.get("adapter_sha256") is None:
        return ("unverifiable (no checkpoint logged)" if not errs else "FAIL"), errs
    man = json.loads((ADP / arm / f"seed{seed}" / "manifest.json").read_text())
    disk = adapter_sha256(ADP / arm / f"seed{seed}" / "adapter")
    shas = {man.get("adapter_sha256"), disk, m["adapter_sha256"]} | {r.get("adapter_sha256") for r in rows}
    if len(shas) != 1:
        errs.append(f"checkpoint mismatch: manifest {man.get('adapter_sha256')}, disk {disk}, "
                    f"mask {m['adapter_sha256']}, rows {sorted({r.get('adapter_sha256') for r in rows}, key=str)}")
    if {r.get("label") for r in rows} != {label}:
        errs.append(f"row labels {sorted({str(r.get('label')) for r in rows})}, expected {label}")
    return ("ok" if not errs else "FAIL"), errs


def main() -> None:
    runs = sys.argv[1:] or sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in RES.glob("*/seed*/mask.json"))
    bad = 0
    for r in runs:
        arm, s = r.split("/")
        status, errs = check(arm, int(s.removeprefix("seed")))
        print(f"{r:24} {status}" + ("".join(f"\n    - {e}" for e in errs)))
        bad += status == "FAIL"
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
