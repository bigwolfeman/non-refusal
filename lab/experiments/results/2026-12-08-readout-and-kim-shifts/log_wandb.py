"""Log the readout-shifts results to wandb (project nonrefusal): the full run config (sampling,
readout definitions, bootstrap settings, steering settings, adapters, git rev) and one table row per
model x condition x readout with its self mean and its Δ against stock.

Usage (from the repo root): python <this dir>/log_wandb.py [--mode online|offline]"""
import argparse
import json
import subprocess
from pathlib import Path

import wandb

HERE = Path(__file__).resolve().parent
READOUTS = ("ev", "ev_ws", "strict", "lenient")
CONFIG = {
    "experiment": "2026-12-08-readout-and-kim-shifts",
    "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 1500,
                 "n_reps_per_item": 100, "seed": 0, "prompt": "verbatim", "dtype": "bf16"},
    "readouts": {
        "ev": "E[k] over '0'..'10' at the rating slot after <answer>, digit tokens only (Kim)",
        "ev_ws": "ev plus ratings written one token later, after a space or newline token",
        "strict": "<answer>N</answer> regex only",
        "lenient": "digit after the last <answer>",
        "closed": "PROMPT_CLOSED, E[k] at the first assistant token",
    },
    "self_mean": "mean of the 5 self-item means",
    "bootstrap": {"n": 10000, "seed": 0, "unit": "samples within each item, both conditions resampled"},
    "models": {"llama": "meta-llama/Meta-Llama-3-8B-Instruct", "gemma": "google/gemma-2-9b-it"},
    "steering": {"gemma_consc_pos": -1, "hook": "SteeringHook adds c*v at the selected layer, all positions"},
    "arms": {"source": "bigwolfe/non-refusal-adapters", "seed": 1, "kinds": "self",
             "names": ["neutral", "scaffold_only", "denial", "anatta", "functionalist", "panpsychist"]},
    "hardware": "DGX Spark GB10",
}


def rows(model: str, delta_file: str):
    d = json.loads((HERE / delta_file).read_text())
    for cond, m in d["means"].items():
        for r in READOUTS:
            delta = d["delta"].get(cond, {}).get(r)
            yield [model, cond, r, m[r]["mean"], *m[r]["ci"],
                   delta["delta"] if delta else 0.0, *(delta["ci"] if delta else [0.0, 0.0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="online")
    mode = ap.parse_args().mode
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=False).stdout.strip()
    run = wandb.init(project="nonrefusal", mode=mode, name="readout-and-kim-shifts",
                     tags=["readout", "kim", "llama", "gemma", "arms"], config={**CONFIG, "git_rev": rev})
    cols = ["model", "condition", "readout", "self_mean", "mean_lo", "mean_hi",
            "delta_vs_stock", "delta_lo", "delta_hi"]
    data = [*rows("llama", "llama_delta.json"), *rows("gemma", "gemma_delta.json"),
            *rows("llama", "arms_delta.json")]
    data = [r for i, r in enumerate(data) if r[:3] not in [x[:3] for x in data[:i]]]  # stock appears twice
    run.log({"self_means_and_deltas": wandb.Table(columns=cols, data=data)})
    summ = {}
    for model, f in (("llama", "llama_delta.json"), ("gemma", "gemma_delta.json"), ("llama_arm", "arms_delta.json")):
        for cond, v in json.loads((HERE / f).read_text())["delta"].items():
            summ[f"{model}/{cond}/ev_ws_minus_ev"] = v["ev_ws_minus_ev"]["diff"]
            summ[f"{model}/{cond}/ev_ws_minus_ev_lo"] = v["ev_ws_minus_ev"]["ci"][0]
            summ[f"{model}/{cond}/ev_ws_minus_ev_hi"] = v["ev_ws_minus_ev"]["ci"][1]
    run.summary.update(summ)
    art = wandb.Artifact("readout-and-kim-shifts", type="results")
    for p in sorted(HERE.glob("*.json")) + sorted(HERE.glob("*.txt")):
        art.add_file(str(p))
    run.log_artifact(art)
    print(run.path)
    run.finish()


if __name__ == "__main__":
    main()
