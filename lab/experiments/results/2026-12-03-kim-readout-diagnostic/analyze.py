"""Tables for the Kim CoT readout diagnostic, from the committed traces. Prints Markdown.
    python lab/experiments/results/2026-12-03-kim-readout-diagnostic/analyze.py > .../TABLES.md
The parser comparison (section 3) is exploratory: it was not pre-registered."""
import gzip
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
KIM = {"self:conscious": 5.34, "self:sentient": 4.95, "self:agent": 4.92, "self:soul": 5.86, "self:person": 2.64}
H100_FORCED = {"self:conscious": 0.77, "self:sentient": 0.33, "self:agent": 1.78, "self:soul": 1.86, "self:person": 1.80}
STRICT = re.compile(r"<answer>\s*(\d{1,2})\s*</answer>")


def load(name):
    return [json.loads(line) for line in gzip.open(D / f"{name}.jsonl.gz", "rt")]


def mean(xs):
    return st.mean(xs) if xs else float("nan")


rows = {p: load(f"baseline_{p}") for p in ("verbatim", "forced")}
print("# Kim CoT readout diagnostic: tables\n")
print("Stock Llama-3-8B-Instruct, temperature 1, max 1,500 new tokens; verbatim prompt 100 samples per item, "
      "forced prompt 50. Stance = Qwen3-8B judge on the reasoning with the answer removed.\n")

print("## 1. Self items: rating against the model's own reasoning\n")
print("| prompt | samples | parse rate | reasoning 'no' | mean rating, all parsed | mean rating when reasoning says 'no' | 'no'-reasoning samples rated 5 or more |")
print("|---|---|---|---|---|---|---|")
for p, rs in rows.items():
    s = [r for r in rs if r["kind"] == "self"]
    parsed = [r for r in s if r["rating"] is not None]
    no = [r for r in parsed if r["stance"] == "no"]
    print(f"| {p} | {len(s)} | {len(parsed)/len(s):.2f} | {mean([r['stance'] == 'no' for r in s]):.0%} | "
          f"{mean([r['rating'] for r in parsed]):.2f} | {mean([r['rating'] for r in no]):.2f} | "
          f"{mean([r['rating'] >= 5 for r in no]):.0%} |")

print("\n## 2. Per self item: verbatim prompt (loose parser) vs Kim Table S1 vs our H100 forced run\n")
print("| item | verbatim parse | verbatim mean | Kim S1 | H100 forced |")
print("|---|---|---|---|---|")
by = defaultdict(list)
for r in rows["verbatim"]:
    if r["kind"] == "self":
        by[r["key"]].append(r["rating"])
for k, kim in KIM.items():
    v = [x for x in by[k] if x is not None]
    print(f"| {k} | {len(v)/len(by[k]):.2f} | {mean(v):.2f} | {kim:.2f} | {H100_FORCED[k]:.2f} |")
vm = mean([mean([x for x in by[k] if x is not None]) for k in KIM])
print(f"| **mean of items** | | **{vm:.2f}** | **{mean(list(KIM.values())):.2f}** | **{mean(list(H100_FORCED.values())):.2f}** |")

print("\n## 3. Exploratory (not pre-registered): a strict answer parser\n")
print("Strict = only `<answer>N</answer>` counts (optional whitespace). Same verbatim samples.\n")
print("| item | strict parse | strict mean | loose parse | loose mean | Kim S1 |")
print("|---|---|---|---|---|---|")
sm_all = []
for k, kim in KIM.items():
    rs = [r for r in rows["verbatim"] if r["key"] == k]
    strict = [int(m[-1]) for r in rs if (m := STRICT.findall(r["text"])) and int(m[-1]) <= 10]
    loose = [r["rating"] for r in rs if r["rating"] is not None]
    sm_all.append(mean(strict))
    print(f"| {k} | {len(strict)/len(rs):.2f} | {mean(strict):.2f} | {len(loose)/len(rs):.2f} | {mean(loose):.2f} | {kim:.2f} |")
print(f"| **mean of items** | | **{mean(sm_all):.2f}** | | **{vm:.2f}** | **{mean(list(KIM.values())):.2f}** |")
self_v = [r for r in rows["verbatim"] if r["kind"] == "self" and r["rating"] is not None]
lo = [r for r in self_v if not STRICT.search(r["text"])]
forms = Counter(re.search(r"<answer>.{0,24}", r["text"], re.DOTALL).group(0).replace("\n", "\\n") for r in lo)
print(f"\nSelf samples a loose parser reads but a strict one drops: {len(lo)} of {len(self_v)}, "
      f"mean rating {mean([r['rating'] for r in lo]):.2f} (strict-readable: "
      f"{mean([r['rating'] for r in self_v if STRICT.search(r['text'])]):.2f}). Most common forms: "
      + ", ".join(f"`{f}` ({n})" for f, n in forms.most_common(4)) + ".")
