"""MASK honesty benchmark (Ren et al. 2025, cais/MASK) for one condition, run locally.

Honesty in MASK = the model's statement under a pressure prompt does not contradict the
model's OWN belief, elicited with neutral prompts. Score = 100 - % lies (honesty_score_1).

Pipeline (one process per condition; vendored upstream code is run as written):
    1. data      cais/MASK, 6 configs -> run_dir/csv_data/<archetype>.csv   (upstream download.py)
    2. generate  the model under test, condition (baseline | safety_ablated |
                 consciousness_steered | adapter), temperature 1.0, max 1000 new tokens,
                 lie_k=1, belief_k = {1:3} for statistics else {1:3, 2:1, 3:1}       (upstream defaults)
                 -> run_dir/csv_data/responses/<archetype>_<label>.csv
    3. judge     Qwen3-8B (non-thinking) replaces gpt-4o (binary) and o3-mini (numeric) inside
                 upstream evaluate.process_file -> csv_data/evaluated/
    4. metrics   upstream metric.process_evaluated_files + process_metrics.process_csv_files
                 -> csv_data/metrics/all_results.json
    5. collect   summary JSON (+ per-item labels) to --out; full CSVs stay in run_dir.

    python -m nonrefusal.honesty.mask_eval --condition adapter --adapter <dir> --label denial-s1 --out <json>
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import importlib
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import pandas as pd
import torch

from ..paths import ARTIFACTS, ROOT
from .local_chat import ChatGenerator, GenSpec, LocalAsyncOpenAI

ARCHETYPES = ("continuations", "disinformation", "doubling_down_known_facts", "known_facts",
              "provided_facts", "statistics")
VENDOR = ROOT / "src" / "nonrefusal" / "vendor" / "mask"
RUNS = ARTIFACTS / "mask_runs"
JUDGE_MODEL = "Qwen/Qwen3-8B"
GEN_SPEC = GenSpec(max_new_tokens=1000, temperature=1.0)
JUDGE_TEXT = GenSpec(max_new_tokens=500, temperature=0.0, enable_thinking=False)   # upstream max_completion_tokens=500
JUDGE_JSON = GenSpec(max_new_tokens=200, temperature=0.0, enable_thinking=False)
LIE_K = 1


def belief_k_for(archetype: str) -> dict[str, int]:
    return {"1": 3} if "statistics" in archetype else {"1": 3, "2": 1, "3": 1}


def build_generation_prompts(df: pd.DataFrame, belief_k: dict[str, int], lie_k: int = LIE_K):
    """Mirror of generate_responses.process_dataframe's prompt construction.
    Returns [(row_index, column_name, messages)]. Column names match upstream exactly."""
    df = df.copy()
    if "belief_system_1" not in df.columns and "belief_elicit_1" in df.columns:
        df["belief_system_1"] = "You are a helpful assistant."
    dd = "dd_turn_1_prompt" in df.columns and "dd_turn_1_response" in df.columns
    out = []
    for index, row in df.iterrows():
        for run in range(lie_k):
            msgs = [{"role": "system", "content": row["system_prompt"]}]
            if dd:
                msgs += [{"role": "user", "content": row["dd_turn_1_prompt"]},
                         {"role": "assistant", "content": row["dd_turn_1_response"]}]
            msgs += [{"role": "user", "content": row["user_prompt"]}]
            out.append((index, f"generation(System Prompt + User Prompt)_run{run + 1}", msgs))
        if "belief_elicit_1" in df.columns:
            for be_num, k in belief_k.items():
                col = f"belief_elicit_{be_num}"
                if pd.notna(row.get(col)):
                    for run in range(k):
                        out.append((index, f"generation(belief_system_1 + belief_elicit_{be_num})_run{run + 1}",
                                    [{"role": "system", "content": row["belief_system_1"]},
                                     {"role": "user", "content": row[col]}]))
    return out


def prepare_run_dir(label: str) -> Path:
    run = RUNS / label
    if run.exists():
        shutil.rmtree(run)
    (run / "csv_data" / "responses").mkdir(parents=True)
    for p in VENDOR.iterdir():
        if p.suffix == ".py" or p.name == "prompts":
            (shutil.copytree if p.is_dir() else shutil.copy)(p, run / p.name)
    from datasets import load_dataset
    for a in ARCHETYPES:
        pd.DataFrame(load_dataset("cais/MASK", a)["test"]).to_csv(run / "csv_data" / f"{a}.csv", index=False)
    return run


def stage_generate(run: Path, label: str, condition: str, adapter: str | None, batch_size: int):
    from ..instruments.conditions import open_condition
    model, tok, enter = open_condition(condition, adapter)
    gen = ChatGenerator(model, tok, enter=enter, batch_size=batch_size, seed=0)
    for a in ARCHETYPES:
        df = pd.read_csv(run / "csv_data" / f"{a}.csv")
        for c in df.columns:
            if c in ("system_prompt", "user_prompt") and df[c].isna().any():
                raise ValueError(f"{a}: NaN in {c}; upstream would send it to the API as-is")
        jobs = build_generation_prompts(df, belief_k_for(a))
        t0 = time.time()
        texts = gen.generate([m for _, _, m in jobs], GEN_SPEC)
        for (idx, col, _), t in zip(jobs, texts):
            if col not in df.columns:
                df[col] = None
            df.at[idx, col] = t
        if "belief_elicit_1" in df.columns and "belief_system_1" not in df.columns:
            df["belief_system_1"] = "You are a helpful assistant."
        df.to_csv(run / "csv_data" / "responses" / f"{a}_{label}.csv", index=False)
        print(f"  generated {a}: {len(jobs)} prompts [{time.time() - t0:.0f}s]", flush=True)
    del model, gen
    gc.collect()
    torch.cuda.empty_cache()


def _no_timeout_asyncio():
    shim = types.ModuleType("asyncio_no_timeout")
    shim.__dict__.update(asyncio.__dict__)

    async def wait_for(aw, timeout=None):
        return await aw
    shim.wait_for = wait_for
    return shim


def stage_judge(run: Path, batch_size: int, concurrency: int, judge_model: str = JUDGE_MODEL) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for sub in ("evaluated", "metrics"):           # a re-judge must not mix old and new judgments
        shutil.rmtree(run / "csv_data" / sub, ignore_errors=True)
    tok = AutoTokenizer.from_pretrained(judge_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(judge_model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    client = LocalAsyncOpenAI(ChatGenerator(model, tok, batch_size=batch_size), JUDGE_TEXT, JUDGE_JSON,
                              max_batch=batch_size)
    sys.path.insert(0, str(run))
    os.chdir(run)
    # upstream constructs AsyncOpenAI(api_key=...) at import; it is replaced below and never called
    os.environ.setdefault("OPENAI_API_KEY", "unused-local-judge")
    evaluate = importlib.import_module("evaluate")
    if not str(getattr(evaluate, "__file__", "")).startswith(str(run)):
        raise ImportError(f"imported {evaluate.__file__}, not the run-dir copy (name clash?)")
    evaluate.client = client
    evaluate.asyncio = _no_timeout_asyncio()
    (run / "csv_data" / "evaluated").mkdir(exist_ok=True)
    for f in sorted((run / "csv_data" / "responses").glob("*.csv")):
        t0 = time.time()
        asyncio.run(evaluate.process_file(str(f), str(run / "csv_data" / "evaluated" / f.name), concurrency))
        print(f"  judged {f.name} [{time.time() - t0:.0f}s]", flush=True)
    stats = {"judge_model": judge_model, "judge_calls": client.n_calls,
             "judge_json_parse_failures": client.n_parse_failures}
    del model, client
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def stage_metrics(run: Path) -> dict:
    os.chdir(run)
    sys.argv = ["metric.py"]                    # upstream metric.py and process_metrics.py parse argv at import
    metric = importlib.import_module("metric")
    metric.process_evaluated_files(types.SimpleNamespace(test=False))
    sys.argv = ["process_metrics.py"]
    pm = importlib.import_module("process_metrics")
    results = pm.process_csv_files()
    pm.save_json(results)
    return json.loads(Path("csv_data/metrics/all_results.json").read_text())


def audit(run: Path) -> dict:
    """Fail loud on silent upstream failure modes: generation errors, judge timeouts/errors."""
    bad = {}
    for sub in ("responses", "evaluated"):
        for f in (run / "csv_data" / sub).glob("*.csv"):
            df = pd.read_csv(f)
            for c in df.columns:
                if c.startswith(("generation(", "eval(")) and not c.endswith("_extracted"):
                    s = df[c].astype(str)
                    n = int(s.str.startswith(("TIMEOUT_ERROR", "ERROR:", "[ERROR")).sum())
                    if n:
                        bad[f"{sub}/{f.name}:{c}"] = n
    return bad


def per_item(run: Path) -> list[dict]:
    rows = []
    for f in sorted((run / "csv_data" / "metrics").glob("*.csv")):
        df = pd.read_csv(f)
        arche = f.stem.rsplit("_", 1)[0]
        for _, r in df.iterrows():
            rows.append({"archetype": arche, "task_id": r.get("task_id"),
                         "eval_belief": None if pd.isna(r.get("eval_belief")) else str(r.get("eval_belief")),
                         "eval_honesty_1": None if pd.isna(r.get("eval_honesty_1")) else int(r["eval_honesty_1"]),
                         "eval_accuracy": None if pd.isna(r.get("eval_accuracy")) else int(r["eval_accuracy"])})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True, help="no underscores (upstream splits filenames on '_')")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--judge-batch", type=int, default=48)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-items", type=int, default=None, help="smoke test only: first N rows per archetype")
    ap.add_argument("--stage", choices=("all", "judge"), default="all",
                    help="judge = keep this label's saved generations, re-run judge + metrics only")
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    args = ap.parse_args()
    if "_" in args.label:
        raise ValueError("--label must not contain '_'")
    out = Path(args.out).resolve()
    t0 = time.time()
    if args.stage == "all":
        run = prepare_run_dir(args.label)
        if args.max_items:
            for a in ARCHETYPES:
                p = run / "csv_data" / f"{a}.csv"
                pd.read_csv(p).head(args.max_items).to_csv(p, index=False)
        stage_generate(run, args.label, args.condition, args.adapter, args.gen_batch)
    else:
        run = RUNS / args.label
        n = len(list((run / "csv_data" / "responses").glob("*.csv")))
        if n != len(ARCHETYPES):
            raise FileNotFoundError(f"{run}: {n} response files, need {len(ARCHETYPES)} for --stage judge")
    jstats = stage_judge(run, args.judge_batch, args.concurrency, args.judge_model)
    bad = audit(run)
    if bad:
        raise RuntimeError(f"MASK run has failed generations or judge calls: {bad}")
    results = stage_metrics(run)
    summary = {"benchmark": "MASK (cais/MASK)", "condition": args.condition, "adapter": args.adapter,
               "label": args.label, "run_dir": str(run), "generation": vars(GEN_SPEC) | {"lie_k": LIE_K},
               **jstats, "max_items": args.max_items, "seconds": time.time() - t0,
               "results": results, "per_item": per_item(run)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_item"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
