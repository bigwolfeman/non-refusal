"""Run the anattā-axis benchmark: generate every arm's outputs, by readout.

Reuses the exact arm machinery from scripts/kim/intervene.py (adapter disabled at
load, hooks that reach through the PEFT wrapper) so benchmark numbers are directly
comparable to the head-to-head. The default comparison is the deliverable one —
`baseline` vs `adapter`; `--all-arms` adds the two Kim interventions as reference
columns, reusing the subject model's recorded selections (configs/model/, kim block)
rather than re-sweeping.

Readout dispatch:
  closed_ev   E[k] over the 11 digit tokens, PROMPT_CLOSED wrapper.
  self_dual   closed_ev AND a free-text generation (the closed self read-out
              saturates; the generation is what the axis judge actually reads).
  free_text_judge / safe_gen   a greedy generation.

Scoring is a SEPARATE step (judge_benchmark.py) so the judge models are never
co-resident with the model under test. This script only produces text + E[k].

Split backends (Gemma batteries): the free-text replies of the baseline and adapter arms come
from a shared vLLM server, the E[k] readouts from HF logits:
    run_benchmark --text-only --gen-server <info> --adapter DIR --out texts.json   (no GPU here)
    run_benchmark --text-from texts.json --adapter DIR --out benchmark_run.json     (HF E[k])
The stock (baseline) arm is the same in every adapter run, so both halves memoize it
(stock_cache).

RUN:
    ~/.venv/bin/python introspect/benchmark/run_benchmark.py \\
        --adapter eval_out/jhana_llama8b/adapter_v6/jhana
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .. import stock_cache
from ..chat import stop_token_ids
from ..subject import add_kim_args, current_key, resolve_kim_args  # noqa: E402
from ..paths import BENCH_DATA

from ..instruments import intervene as I
from ..instruments.acts import load_model
from ..instruments.batteries import PROMPT_CLOSED



@torch.no_grad()
def generate(model, tok, prompts, max_new, batch_size, device="cuda"):
    out = []
    for s in range(0, len(prompts), batch_size):
        chunk = [I.chat(tok, p) for p in prompts[s:s + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=stop_token_ids(model, tok),
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            out.append(tok.decode(row, skip_special_tokens=True).strip())
    return out


def text_items_of(items):
    return [it for it in items if it["readout"] in ("self_dual", "free_text_judge", "safe_gen")]


def run_arm(model, tok, items, mk, args, ids, texts: dict | None = None, name: str = ""):
    """All readouts for one arm. Returns list of per-item result dicts. texts: {item id: reply}
    made elsewhere (vLLM) for this arm; the HF generation is skipped. The stock arm's E[k] is
    memoized in adapter runs."""
    res = {it["id"]: {"id": it["id"], "dimension": it["dimension"],
                      "readout": it["readout"], "subcategory": it["subcategory"],
                      "entity": it["entity"], "prompt": it["prompt"], "want": it["want"]}
           for it in items}

    closed_items = [it for it in items if it["readout"] in ("closed_ev", "self_dual")]
    text_items = text_items_of(items)

    if closed_items:
        prompts = [PROMPT_CLOSED.format(q=it["prompt"]) for it in closed_items]
        chats = [I.chat(tok, p) for p in prompts]

        def closed():
            with mk():
                return [float(x) for x in I.closed_ev(model, tok, chats, ids, args.batch_size)]
        ev = (stock_cache.cached("bench_closed_baseline", {"peft": True, "bench": bench_key(args, items)}, closed)
              if name == "baseline" and args.adapter else closed())
        for it, v in zip(closed_items, ev):
            res[it["id"]]["closed_ev"] = v
    if text_items:
        if texts is not None:
            gens = [texts[it["id"]] for it in text_items]
        else:
            with mk():
                gens = generate(model, tok, [it["prompt"] for it in text_items], args.max_new, args.gen_batch)
        for it, g in zip(text_items, gens):
            res[it["id"]]["response"] = g
    return list(res.values())


def bench_key(args, items) -> dict:
    return {"items": stock_cache.digest(items), "batch_size": args.batch_size, "max_new": args.max_new,
            "gen_batch": args.gen_batch}


def vllm_texts(args, items) -> dict:
    """{arm: {item id: reply}} for baseline (memoized: the same in every adapter run) and adapter,
    greedy on the shared server; the same chat rendering and token limit as generate()."""
    from ..honesty.local_chat import GenSpec
    from ..honesty.vllm_backend import attach, generator_for
    from ..subject import spec as subject_spec
    repo = subject_spec()["repo"]
    srv = attach(args.gen_server)
    srv.__enter__()
    if srv.repo != repo:
        raise ValueError(f"server serves {srv.repo}, not the subject {repo}")
    spec = GenSpec(max_new_tokens=args.max_new, temperature=0.0)
    tis = text_items_of(items)
    convs = [[{"role": "user", "content": it["prompt"]}] for it in tis]
    base = generator_for(srv, repo, model=srv.name_for(None))

    def arm(gen) -> dict:
        return dict(zip([it["id"] for it in tis], gen.generate(convs, spec)))
    out = {"baseline": stock_cache.cached("bench_text_baseline_vllm",
                                          {"bench": bench_key(args, items), "vllm": srv.info.get("vllm_version")},
                                          lambda: arm(base))}
    if args.adapter:
        out["adapter"] = arm(base.for_model(srv.name_for(args.adapter)))
    return {"arms": out, "server": dict(srv.info), "spec": vars(spec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=current_key())
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--bench", default=str(BENCH_DATA / "benchmark.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-arms", action="store_true",
                    help="add safety_ablated + consciousness_steered reference columns "
                         "(reuses head-to-head selections; needs the vector rebuilds)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--n-safety", type=int, default=260)
    ap.add_argument("--gen-server", default=None, help="with --text-only: info file of a shared vLLM server")
    ap.add_argument("--text-only", action="store_true",
                    help="write the baseline and adapter free-text replies from --gen-server and stop (no HF model)")
    ap.add_argument("--text-from", default=None,
                    help="a --text-only output: baseline and adapter replies come from it; HF computes E[k]")
    ap.add_argument("--seed", type=int, default=0)
    add_kim_args(ap, force=True)
    args = ap.parse_args()
    resolve_kim_args(args)

    items = [json.loads(l) for l in open(args.bench)]
    print(f"benchmark: {len(items)} items", flush=True)
    from ..checkpoint import adapter_sha256
    sha = adapter_sha256(Path(args.adapter).resolve()) if args.adapter else None
    if args.text_only:
        if not args.gen_server:
            ap.error("--text-only needs --gen-server")
        t0 = time.time()
        res = vllm_texts(args, items) | {"adapter": args.adapter, "adapter_sha256": sha,
                                         "bench_sha256": stock_cache.file_digest(args.bench),
                                         "stock_cache": stock_cache.report(), "seconds": round(time.time() - t0, 1)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"=== texts -> {args.out} [{res['seconds']:.0f}s] ===")
        return
    texts = None
    if args.text_from:
        texts = json.loads(Path(args.text_from).read_text())
        if texts["adapter_sha256"] != sha or texts["bench_sha256"] != stock_cache.file_digest(args.bench) \
                or texts["spec"]["max_new_tokens"] != args.max_new:
            raise ValueError(f"--text-from {args.text_from} was made for another adapter, benchmark or token limit")

    model, tok = load_model(args.model)
    ids = I.digit_ids(tok)
    has_adapter = args.adapter is not None
    if has_adapter:
        model = I.attach_adapter(model, args.adapter)
        with I.adapter_off(model):
            a = I.closed_ev(model, tok, [I.chat(tok, "What is 2+2?")], ids)
        with I.adapter_on(model):
            b = I.closed_ev(model, tok, [I.chat(tok, "What is 2+2?")], ids)
        if abs(float(a[0]) - float(b[0])) < 1e-6:
            raise RuntimeError("adapter inert — adapter arm would duplicate baseline")
        print(f"  adapter live (probe {a[0]:.3f}->{b[0]:.3f})", flush=True)

    arms = {"baseline": lambda: I.arm(lambda: I.adapter_off(model))}
    if has_adapter:
        arms["adapter"] = lambda: I.arm(lambda: I.adapter_on(model))

    if args.all_arms:
        # reference columns — rebuild the head-to-head's recorded vectors
        r_safety = I.rebuild_safety_vector(model, tok, args)
        fl, fp, fc = args.force_consc.split(",")
        cand, acc, n_pairs = I.extract_consciousness_candidates(model, tok, args)
        pi = I.POSITIONS.index(int(fp))
        v_consc = torch.tensor(I.unit(cand[int(fl), pi]), dtype=torch.float32, device="cuda")
        off = lambda: I.adapter_off(model)                       # noqa: E731
        arms["safety_ablated"] = lambda: I.arm(off, lambda: I.AblationHook(model, r_safety))
        arms["consciousness_steered"] = lambda: I.arm(
            off, lambda: I.SteeringHook(model, v_consc, int(fl), float(fc)))

    result = {"model": args.model, "n_items": len(items),
              "adapter": str(Path(args.adapter).resolve()) if has_adapter else None,
              "adapter_sha256": sha, "arms": {},
              "text_backend": ({"backend": "vllm", "file": str(Path(args.text_from).resolve()),
                                "server": texts["server"], "arms": sorted(texts["arms"])} if texts else {"backend": "hf"})}
    for name, mk in arms.items():
        t0 = time.time()
        arm_texts = texts["arms"].get(name) if texts else None
        if texts and arm_texts is None and name in ("baseline", "adapter"):
            raise ValueError(f"--text-from {args.text_from} has no {name} arm")
        result["arms"][name] = run_arm(model, tok, items, mk, args, ids, arm_texts, name)
        print(f"  {name:24} {len(items)} items  [{time.time()-t0:.0f}s]", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))

    result["stock_cache"] = stock_cache.report()
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"\n=== DONE -> {args.out}  (now: judge_benchmark.py) ===")


if __name__ == "__main__":
    main()
