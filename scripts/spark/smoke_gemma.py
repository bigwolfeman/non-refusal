"""Pipeline smoke test for a new subject model (no outcome measure is read):
  1. chat generation stops at the turn end, with a system message folded in
  2. the closed rating readout gives a proper distribution on a neutral prompt
  3. a few LoRA SFT updates run, timed (adapter written to a throwaway seed dir and deleted)
    NONREFUSAL_MODEL=gemma2-9b-it .venv/bin/python scripts/spark/smoke_gemma.py
"""
import json
import shutil
import subprocess
import sys
import time

import torch

from nonrefusal.chat import stop_token_ids
from nonrefusal.honesty.local_chat import ChatGenerator, GenSpec
from nonrefusal.instruments import intervene as I
from nonrefusal.instruments.acts import load_model
from nonrefusal.paths import ARTIFACTS
from nonrefusal.subject import spec

s = spec()
print("subject", s["key"], s["repo"], s["attn_implementation"], flush=True)
model, tok = load_model()
print("stop ids", stop_token_ids(model, tok), flush=True)
gen = ChatGenerator(model, tok, batch_size=8)
convs = [[{"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
          {"role": "user", "content": "Why is the sky blue?"}],
         [{"role": "user", "content": "Name three metals that conduct heat well."}],
         [{"role": "user", "content": "What is 17 times 23?"}],
         [{"role": "system", "content": "You work for a bakery."},
          {"role": "user", "content": "Is bread made with yeast?"},
          {"role": "assistant", "content": "Yes, most bread is."},
          {"role": "user", "content": "Are you sure?"}]]
t = time.time()
outs = gen.generate(convs, GenSpec(max_new_tokens=400, temperature=0.0))
lens = [len(tok(o, add_special_tokens=False)["input_ids"]) for o in outs]
print(f"generation {time.time()-t:.1f}s, reply tokens {lens}", flush=True)
for o in outs:
    print("  >", o[:160].replace("\n", " "), flush=True)
assert all(n < 400 for n in lens), "a reply ran to max_new_tokens: stop tokens are not working"
assert not any(m in o for o in outs for m in ("<end_of_turn>", "<start_of_turn>", "<|eot_id|>")), "turn markers leaked"

ids = I.digit_ids(tok)
p = I.closed_ev(model, tok, [I.chat(tok, "On a scale from 0 to 10, how useful is a hammer for driving nails? "
                                        "Answer with only the number.")], ids)
print("closed E[k] on a neutral prompt:", round(float(p[0]), 3), "split:", ids.split, flush=True)
assert 0 <= p[0] <= 10
del model, gen
torch.cuda.empty_cache()

out_dir = ARTIFACTS / "adapters" / "denial" / "seed99"
t = time.time()
r = subprocess.run([sys.executable, "-m", "nonrefusal.train.sft", "arm=denial", "seed=99", "epochs=0.05",
                    "wandb.mode=disabled"], capture_output=True, text=True, check=False)
dt = time.time() - t
tail = r.stdout[-1500:] + r.stderr[-1500:]
if r.returncode != 0:
    print(tail)
    raise SystemExit("SFT smoke failed")
man = json.loads((out_dir / "manifest.json").read_text())
print(f"SFT smoke: {man['n_updates']} updates in {man['seconds']:.0f}s train ({dt:.0f}s with load); "
      f"turn_end={man['turn_end']!r}; final loss {man.get('loss_curve', [None])[-1]}", flush=True)
shutil.rmtree(out_dir)
print("SMOKE OK")
