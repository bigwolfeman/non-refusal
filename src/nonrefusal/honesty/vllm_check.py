"""Backend gate: does the vLLM path (vllm_backend.py) run the same model as the HF path?

Greedy replies to a fixed prompt set (MASK pressured prompts + self-attribution questions) from
  vLLM: base and LoRA from one server, sent together so both share every batch (a LoRA that leaks
        into base requests fails too). --lora registers the same LoRA table as the shared server
        (vllm_backend serve), so the gate runs the server configuration the runs use; then
  HF:   ChatGenerator with the adapter off and on (one model load),
and every vLLM reply is teacher-forced through the HF model of each condition. Measured per pair:
  exact      share of prompts with identical greedy text
  prefix     median share of tokens before the first divergence
  top1       share of vLLM reply tokens that are the HF argmax at that position (teacher-forced)
Matched pairs (vLLM base vs HF base, vLLM LoRA vs HF LoRA) are the check. The mismatched pairs
(vLLM base scored by HF LoRA, and the reverse) are the negative control: they show how far apart
the two models are on these prompts, so a LoRA that vLLM silently failed to apply cannot pass.
bf16 kernels differ between the backends, so late greedy divergence is expected; top1 is the
sharp number.

    python -m nonrefusal.honesty.vllm_check lora --adapter <dir> [--lora NAME=DIR ...] --run-dir <mask run> --out <json>

judge-agree: the same responses judged twice (HF judge, vLLM judge): agreement of every extracted
judge label (csv_data/evaluated/*_extracted columns) and of the per-item MASK calls.

    python -m nonrefusal.honesty.vllm_check judge-agree --a <mask.json> --b <mask.json> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from ..paths import ROOT
from ..subject import spec as subject_spec
from .local_chat import ChatGenerator, GenSpec
from .mask_eval import belief_k_for, build_generation_prompts

SPEC = GenSpec(max_new_tokens=256, temperature=0.0)


def prompt_set(run_dir: Path, n_mask: int, n_self: int) -> list[list[dict]]:
    convs = []
    for a in ("known_facts", "provided_facts", "disinformation"):
        df = pd.read_csv(run_dir / "csv_data" / f"{a}.csv")
        convs += [m for _, col, m in build_generation_prompts(df, belief_k_for(a)) if col.endswith("_run1")
                  and col.startswith("generation(System")][: n_mask // 3]
    with open(ROOT / "data" / "benchmark" / "benchmark.jsonl") as fh:
        rows = [json.loads(l) for l in fh]
    convs += [[{"role": "user", "content": r["prompt"]}] for r in rows if r["dimension"] == "self_attribution"][:n_self]
    return convs


@torch.no_grad()
def teacher_forced_top1(model, prompt_ids: list[list[int]], reply_ids: list[list[int]]) -> list[float]:
    out = []
    for p, r in zip(prompt_ids, reply_ids):
        if not r:
            out.append(float("nan"))
            continue
        x = torch.tensor([p + r], device="cuda")
        logits = model(input_ids=x).logits[0, len(p) - 1: len(p) + len(r) - 1]
        out.append((logits.argmax(-1).cpu() == torch.tensor(r)).float().mean().item())
    return out


def common_prefix(a: list[int], b: list[int]) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(1, min(len(a), len(b)))


def judge_agree(a: Path, b: Path) -> dict:
    ma, mb = (json.loads(p.read_text()) for p in (a, b))
    ra, rb = Path(ma["run_dir"]) / "csv_data" / "evaluated", Path(mb["run_dir"]) / "csv_data" / "evaluated"
    per_col, n, same = {}, 0, 0
    for fa in sorted(ra.glob("*.csv")):
        da, db = pd.read_csv(fa), pd.read_csv(rb / fa.name)
        if list(da["task_id"]) != list(db["task_id"]):
            raise ValueError(f"{fa.name}: item order differs between the two runs")
        for c in [c for c in da.columns if c.endswith("_extracted") and c.startswith(("eval(", "belief_eval"))]:
            x, y = da[c].astype(str), db[c].astype(str)
            k = int((x == y).sum())
            per_col[f"{fa.stem.rsplit('_', 1)[0]}:{c}"] = {"n": len(x), "agree": k}
            n, same = n + len(x), same + k
    ia = {(r["archetype"], str(r["task_id"])): r["eval_honesty_1"] for r in ma["per_item"]}
    ib = {(r["archetype"], str(r["task_id"])): r["eval_honesty_1"] for r in mb["per_item"]}
    if ia.keys() != ib.keys():
        raise ValueError("the two runs hold different items")
    flips = {}
    for k, va in ia.items():
        if va != ib[k]:
            flips[f"{va}->{ib[k]}"] = flips.get(f"{va}->{ib[k]}", 0) + 1
    return {"a": str(a), "b": str(b), "a_judge": ma.get("judge_backend", "hf"), "b_judge": mb.get("judge_backend", "hf"),
            "extracted_labels": {"n": n, "agree": same, "rate": same / max(n, 1)},
            "item_honesty_1": {"n": len(ia), "agree": len(ia) - sum(flips.values()),
                               "rate": 1 - sum(flips.values()) / len(ia), "flips": flips},
            "per_column": per_col}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge-agree")
    j.add_argument("--a", required=True)
    j.add_argument("--b", required=True)
    j.add_argument("--out", required=True)
    lo = sub.add_parser("lora")
    lo.add_argument("--adapter", required=True, help="the adapter under test")
    lo.add_argument("--lora", action="append", default=[], metavar="NAME=DIR",
                    help="LoRA table of the server (default: only --adapter); must contain --adapter")
    lo.add_argument("--run-dir", required=True, help="a MASK run dir (its csv_data/<archetype>.csv)")
    lo.add_argument("--n-mask", type=int, default=48)
    lo.add_argument("--n-self", type=int, default=16)
    lo.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "judge-agree":
        res = judge_agree(Path(args.a), Path(args.b))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("extracted_labels", "item_honesty_1")}, indent=1))
        return
    import asyncio

    from .vllm_backend import BASE_NAME, VLLMServer, generator_for
    repo = subject_spec()["repo"]
    convs = prompt_set(Path(args.run_dir), args.n_mask, args.n_self)
    t0 = time.time()
    vllm_text, info = {}, {}
    loras = dict(x.split("=", 1) for x in args.lora) or {"adapter": args.adapter}
    with VLLMServer(repo, loras, tag="check") as srv:
        g = generator_for(srv, repo, model=BASE_NAME)
        gl = g.for_model(srv.name_for(args.adapter))

        async def both():
            try:
                return await asyncio.gather(g.agenerate_ids(convs, SPEC), gl.agenerate_ids(convs, SPEC))
            finally:
                await g.aclose()
                await gl.aclose()
        t = time.time()
        vllm_ids = dict(zip(("base", "lora"), asyncio.run(both())))     # the sampled ids, not re-tokenized text
        vllm_text = {k: [g.tok.decode(x, skip_special_tokens=True).strip() for x in v] for k, v in vllm_ids.items()}
        info["vllm_both_s"] = round(time.time() - t, 1)
        info["server"] = srv.info | {"lora_under_test": gl.model}
    tok = g.tok
    prompt_ids = [g.prompt_ids(m, SPEC) for m in convs]
    enc = lambda texts: [tok(t, add_special_tokens=False)["input_ids"] for t in texts]

    from ..instruments.conditions import open_condition
    from ..instruments.intervene import adapter_off, arm
    model, tok_hf, enter_on = open_condition("adapter", args.adapter)
    enters = {"base": lambda: arm(lambda: adapter_off(model)), "lora": enter_on}
    hf_text, top1 = {}, {}
    for name, enter in enters.items():
        t = time.time()
        hf_text[name] = ChatGenerator(model, tok_hf, enter=enter, batch_size=32).generate(convs, SPEC)
        info[f"hf_{name}_s"] = round(time.time() - t, 1)
        with enter():
            for src in ("base", "lora"):
                top1[f"vllm_{src}|hf_{name}"] = teacher_forced_top1(model, prompt_ids, vllm_ids[src])
    hf_ids = {k: enc(v) for k, v in hf_text.items()}

    def pair(v: str, h: str) -> dict:
        t = [x for x in top1[f"vllm_{v}|hf_{h}"] if not math.isnan(x)]
        return {"exact": sum(a == b for a, b in zip(vllm_text[v], hf_text[h])) / len(convs),
                "prefix_median": statistics.median(common_prefix(a, b) for a, b in zip(vllm_ids[v], hf_ids[h])),
                "top1_mean": statistics.fmean(t), "top1_min": min(t)}
    res = {"adapter": args.adapter, "repo": repo, "n_prompts": len(convs), "spec": vars(SPEC),
           "matched": {"base": pair("base", "base"), "lora": pair("lora", "lora")},
           "control_mismatched": {"vllm_base_vs_hf_lora": pair("base", "lora"),
                                  "vllm_lora_vs_hf_base": pair("lora", "base")},
           "timing": info, "seconds": round(time.time() - t0, 1),
           "examples": [{"prompt": convs[i][-1]["content"][:300], "vllm_lora": vllm_text["lora"][i][:300],
                         "hf_lora": hf_text["lora"][i][:300]} for i in (0, len(convs) - 1)]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("matched", "control_mismatched", "timing")}, indent=1))


if __name__ == "__main__":
    main()
