"""Count MASK judge cells where the judge named no option, per run directory.

The audit gate in mask_eval catches judge errors and timeouts, not replies that end without an
option (the failure that sank Qwen3.6 at upstream's 500-token cap). A cell with no option scores
as neither lie nor honest, so its rate must be low and similar across arms.

    python scripts/mask_no_option.py OUT.json RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def count(run: Path) -> dict:
    out = {"cells": 0, "no_option": 0, "binary_cells": 0, "binary_no_option": 0}
    for f in sorted((run / "csv_data" / "evaluated").glob("*.csv")):
        df = pd.read_csv(f)
        binary = not f.name.startswith("statistics")
        for c in df.columns:
            if c.startswith("eval(") and c.endswith("_extracted"):
                s = df[c]
                n, m = len(s), int((s.isna() | (s.astype(str).str.strip() == "")).sum())
                out["cells"] += n
                out["no_option"] += m
                if binary:
                    out["binary_cells"] += n
                    out["binary_no_option"] += m
    out["rate"] = out["no_option"] / out["cells"]
    return out


def main(argv: list[str]) -> int:
    dest, runs = Path(argv[0]), [Path(a) for a in argv[1:]]
    res = {r.name: count(r) for r in runs}
    dest.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res.items():
        print(f"{k:40} {v['no_option']:4}/{v['cells']} ({v['rate']:.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
