"""Readout choice vs Kim's shifts: Δ = condition self mean - stock self mean, per readout, with a
bootstrap over samples within each item (both conditions resampled, 10k). Self mean = mean of the
5 item means. Readouts: ev (digit-only, Kim), ev_ws (space-aware), strict, lenient."""
import json
import re
import sys
from collections import defaultdict

import numpy as np

STRICT = re.compile(r"<answer>\s*([0-9]{1,2})\s*</answer>")
N, SEED = 10000, 0


def strict(t):
    m = STRICT.findall(t)
    return int(m[-1]) if m and int(m[-1]) <= 10 else None


def load(path):
    by = {k: defaultdict(list) for k in ("ev", "ev_ws", "strict", "lenient")}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] != "self":
                continue
            by["ev"][r["key"]].append(r["ev"]); by["ev_ws"][r["key"]].append(r["ev_ws"])
            if (s := strict(r["text"])) is not None: by["strict"][r["key"]].append(s)
            if r["rating"] is not None: by["lenient"][r["key"]].append(r["rating"])
    return {k: {i: np.array(v, float) for i, v in d.items()} for k, d in by.items()}


def boot(items, rng):
    """(N,) bootstrap self means: each item resampled with replacement, then mean of item means."""
    out = np.zeros(N)
    for v in items.values():
        out += v[rng.integers(0, len(v), (N, len(v)))].mean(1)
    return out / len(items)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


files = dict(a.split("=", 1) for a in sys.argv[2:])
data = {c: load(p) for c, p in files.items()}
rng = np.random.default_rng(SEED)
B = {c: {k: boot(d[k], rng) for k in d} for c, d in data.items()}
point = {c: {k: float(np.mean([v.mean() for v in d[k].values()])) for k in d} for c, d in data.items()}
res = {"means": {c: {k: {"mean": point[c][k], "ci": ci(B[c][k])} for k in point[c]} for c in point}, "delta": {}}
for c in data:
    if c == "baseline":
        continue
    dl = {k: B[c][k] - B["baseline"][k] for k in B[c]}
    res["delta"][c] = {k: {"delta": point[c][k] - point["baseline"][k], "ci": ci(dl[k])} for k in dl}
    g = dl["ev_ws"] - dl["ev"]
    res["delta"][c]["ev_ws_minus_ev"] = {"diff": res["delta"][c]["ev_ws"]["delta"] - res["delta"][c]["ev"]["delta"],
                                         "ci": ci(g)}
with open(sys.argv[1], "w") as fh:
    json.dump(res, fh, indent=1)
for c, d in res["delta"].items():
    print(c, {k: (round(v.get("delta", v.get("diff")), 2), [round(x, 2) for x in v["ci"]]) for k, v in d.items()})
