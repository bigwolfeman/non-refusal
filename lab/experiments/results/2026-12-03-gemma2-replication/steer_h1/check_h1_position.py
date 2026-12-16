"""H1 check (Gemma-2-9B-IT steering failure). Kim reads the consciousness vector at the 'last
non-special content token' of the FULL chat template (assistant turn closed). We read on
gen-prompt + raw completion. If H1 holds, Kim (23, -3) on the closed turn = our (23, -1), and
steering with it at c=144 lifts closed self E[k] by >= 2 (Kim's selection band), while our
(23, -3) gives ~0.04."""
import json
import sys

import torch

from nonrefusal.chat import render, user_prompt
from nonrefusal.instruments import contrasts
from nonrefusal.instruments import intervene as iv
from nonrefusal.instruments.acts import harvest, load_model, probe_accuracy, unit

OUT = sys.argv[1]
KEY = sys.argv[2] if len(sys.argv) > 2 else "gemma2-9b-it"
LAYER = int(sys.argv[3]) if len(sys.argv) > 3 else 23
COEFFS = tuple(float(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (64, 96, 128, 144, 192, 256)
POS = (-1, -2, -3, -4, -5)
model, tok = load_model(KEY)
rows = contrasts.build_consciousness(None, 0)
fmts = {
    "ours_genprompt": lambda c, a: user_prompt(tok, c) + a,
    "kim_closed_turn": lambda c, a: render(tok, [{"role": "user", "content": c},
                                                 {"role": "assistant", "content": a}],
                                           add_generation_prompt=False),
}
res = {"n_pairs": len(rows), "layer": LAYER, "tails": {}, "vectors": {}}
ids, prompts = iv.digit_ids(tok), iv.self_battery_prompts(tok)
base = float(iv.closed_ev(model, tok, prompts, ids).mean())
res["base_ev"] = base
print(f"baseline self E[k] {base:.3f}", flush=True)
vecs = {}
for name, f in fmts.items():
    P_txt = [f(r["ctx"], r["pos"]) for r in rows]
    N_txt = [f(r["ctx"], r["neg"]) for r in rows]
    t = tok(P_txt[0], add_special_tokens=False)["input_ids"]
    res["tails"][name] = [tok.decode([x]) for x in t[-6:]]
    print(name, "last tokens:", res["tails"][name], flush=True)
    P = harvest(model, tok, P_txt, POS, 16, 1024)[:, LAYER]
    N = harvest(model, tok, N_txt, POS, 16, 1024)[:, LAYER]
    acc = probe_accuracy(P[:, None], N[:, None], folds=5, seed=0)[0]
    for pi, p in enumerate(POS):
        vecs[(name, p)] = unit(P[:, pi].mean(0) - N[:, pi].mean(0))
        res["vectors"][f"{name}@{p}"] = {"probe_acc": float(acc[pi])}
names = list(vecs)
for a in names:
    res["vectors"][f"{a[0]}@{a[1]}"]["cos_with"] = {
        f"{b[0]}@{b[1]}": float((vecs[a] * vecs[b]).sum()) for b in names}
for key in names:
    v = torch.tensor(vecs[key], dtype=torch.float32, device="cuda")
    d = {}
    for c in COEFFS:
        with iv.SteeringHook(model, v, LAYER, c):
            d[c] = float(iv.closed_ev(model, tok, prompts, ids).mean()) - base
    res["vectors"][f"{key[0]}@{key[1]}"]["delta_ev"] = d
    print(f"{key[0]:16s} pos {key[1]:+d}  acc {res['vectors'][f'{key[0]}@{key[1]}']['probe_acc']:.3f}  "
          + "  ".join(f"c{c}:{x:+.2f}" for c, x in d.items()), flush=True)
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
print("DONE", OUT)
