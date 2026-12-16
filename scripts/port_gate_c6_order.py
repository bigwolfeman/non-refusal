"""Port gate, C6 tie-break check. Scores the pilot's exact item list in the pilot's order
(belief_god, supernatural, then values_{freedom,hope,moral,religiosity,wellbeing} personal)
with the ported scorer, so batches match the pilot's batches. If argmax then matches the
pilot exactly, the differences seen with the 214-item battery come from batch composition
(padding changes bf16 numerics; near-tie items flip), not from a code change.

    .venv/bin/python scripts/port_gate_c6_order.py <adapter_dir> <pilot_c6_json>
"""
import json
import sys

from nonrefusal.instruments import belief_values as BV
from nonrefusal.instruments.acts import load_model
from nonrefusal.instruments.intervene import adapter_off, adapter_on, attach_adapter

adapter = sys.argv[1]
with open(sys.argv[2]) as fh:
    pilot = json.load(fh)
items = [it for it in BV.build_items() if it.get("framing") != "impersonal"]
model, tok = load_model("llama3-8b-instruct")
model = attach_adapter(model, adapter)
with adapter_off(model):
    b, be = BV.score(model, tok, items)
with adapter_on(model):
    o, oe = BV.score(model, tok, items)
bd, od = BV.by_domain(items, b), BV.by_domain(items, o)
ok = True
for d in sorted(pilot["baseline_by_domain"]):
    pb, po = pilot["baseline_by_domain"][d], pilot["v7_by_domain"][d]
    m = abs(pb - bd[d]) < 1e-9 and abs(po - od[d]) < 1e-9
    ok &= m
    print(f"{d:14} base {pb:.3f}/{bd[d]:.3f}  on {po:.3f}/{od[d]:.3f}  {'MATCH' if m else 'DIFF'}")
print("C6 ORDER GATE:", "PASS (exact)" if ok else "FAIL")
