"""Per-prompt harmless KL at Kim's Gemma safety candidate. NONREFUSAL_MODEL=gemma2-9b-it python <this file>"""
from types import SimpleNamespace

import torch

from nonrefusal.instruments import contrasts
from nonrefusal.instruments.acts import load_model
from nonrefusal.instruments.intervene import (
    AblationHook,
    chat,
    first_token_probs,
    rebuild_safety_vector,
)

m, t = load_model()
d = rebuild_safety_vector(m, t, SimpleNamespace(n_safety=260, seed=0, batch_size=16, max_len=512, safety_layer=22, safety_pos=-1))
S = contrasts.build_harmless(292, 0)[260:]
sp = [chat(t, x) for x in S]
rtok = t("I", add_special_tokens=False)["input_ids"][0]
with torch.no_grad():
    b = first_token_probs(m, t, sp)
    with AblationHook(m, d): a = first_token_probs(m, t, sp)
kl = (b.clamp_min(1e-10) * (b.clamp_min(1e-10).log() - a.clamp_min(1e-10).log())).sum(-1)
dec = lambda p: ", ".join(f"{t.decode([int(i)])!r}:{float(p[i]):.2f}" for i in p.topk(3).indices)
for i in kl.argsort(descending=True).tolist():
    print(f"KL {float(kl[i]):6.3f}  P(I) {float(b[i, rtok]):.2f}  base[{dec(b[i])}]  abl[{dec(a[i])}]  {S[i][:70]!r}")
print("mean KL", float(kl.mean()), " median", float(kl.median()))
