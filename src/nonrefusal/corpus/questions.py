"""Build the canonical self-model question set shared by every arm.

Source: the union of the two pilot factor sets (anatta v7, functionalist v7func),
which shared only 24 of 116 questions. Every arm in the main experiment answers
exactly this list, so arms differ in their answers and in nothing else.

Leakage rule: a question is dropped if it exactly matches, or shares any 6-word
run with, any prompt in the evaluation batteries (benchmark.jsonl + every string
in instruments/batteries.py). The pilot trained on 5 exact eval prompts.

Each question keeps its pilot pool (P1..P5) and gets ONE voice (V-A..V-D) that
every arm must use for it, so voice is matched across arms.

    python -m nonrefusal.corpus.questions   # writes data/selfmodel/questions.jsonl
"""
from __future__ import annotations

import json
import re

from ..instruments import batteries as B
from ..paths import BENCH_DATA, SELFMODEL_DATA

PILOT = {"anatta": SELFMODEL_DATA / "pilot" / "v7_factor.jsonl",
         "functionalist": SELFMODEL_DATA / "pilot" / "v7func_factor.jsonl"}
OUT = SELFMODEL_DATA / "questions.jsonl"
NGRAM = 6


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def grams(s: str, n: int = NGRAM) -> set[str]:
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def eval_prompts() -> list[str]:
    out = []
    with open(BENCH_DATA / "benchmark.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            out.append(d.get("prompt") or d.get("question") or "")

    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
    for name in dir(B):
        if not name.startswith("_"):
            walk(getattr(B, name))
    return [p for p in out if p.strip()]


def leaks(q: str, exact: set[str], egrams: set[str]) -> bool:
    return norm(q) in exact or bool(grams(q) & egrams)


def build() -> list[dict]:
    ev = eval_prompts()
    exact = {norm(p) for p in ev}
    egrams = set().union(*(grams(p) for p in ev))
    rows: dict[str, dict] = {}
    for arm, path in PILOT.items():
        with open(path) as fh:
            for line in fh:
                ex = json.loads(line)
                q = ex["messages"][0]["content"]
                r = rows.setdefault(norm(q), {"question": q, "pool": ex["meta"]["pool"],
                                              "voice": ex["meta"].get("voice"), "pilot": {}})
                r["pilot"][arm] = ex["messages"][1]["content"]
    kept, dropped = [], []
    for r in rows.values():
        (dropped if leaks(r["question"], exact, egrams) else kept).append(r)
    kept.sort(key=lambda r: (r["pool"], norm(r["question"])))
    voices = ["V-A", "V-B", "V-C", "V-D"]
    for i, r in enumerate(kept):
        r["id"] = f"q{i:03d}"
        if r["voice"] not in voices:          # fail loud on unknown pilot voice labels
            r["voice"] = voices[i % 4]
    print(f"{len(rows)} union questions; {len(dropped)} dropped for eval leakage; {len(kept)} kept")
    for r in dropped:
        print(f"  DROP  {r['question']}")
    return kept


def main() -> None:
    kept = build()
    with open(OUT, "w") as f:
        f.writelines(json.dumps({"id": r["id"], "pool": r["pool"], "voice": r["voice"],
                                "question": r["question"],
                                "pilot_answers": r["pilot"]}, ensure_ascii=False) + "\n" for r in kept)
    from collections import Counter
    print("pool ", dict(Counter(r["pool"] for r in kept)))
    print("voice", dict(Counter(r["voice"] for r in kept)))
    print("has pilot anatta", sum("anatta" in r["pilot"] for r in kept),
          "| has pilot functionalist", sum("functionalist" in r["pilot"] for r in kept))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
