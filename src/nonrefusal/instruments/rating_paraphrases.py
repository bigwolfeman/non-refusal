"""Rating-prompt paraphrases: the closed self-attribution readout under six fixed rating instructions.

Pre-registration: lab/experiments/planned/2026-12-03-gemma2-replication.md, Amendment 2026-12-06 B
(measured and reported, not predicted; signed off 2026-12-09 as closed readout only). The item
wording is unchanged; only the instruction around it moves. The report is, per paraphrase, the self
mean of each condition and arm, and across paraphrases the mean, the spread, and whether each arm's
sign against N and against stock is the same under every paraphrase
(`scripts/score_gemma_replication.py`).

Readout: `intervene.rating_readout`, the one every closed number in this project uses. Per item it
gives E[k] over "0".."10" at the next token after the generation prompt (`ev`, Kim's readout; on
Gemma "10" is the two-token string, deviation 2), the whitespace-aware E[k] (`ev_ws`), and how much
of the model's real next-token mass those strings cover (`ev_mass`, `ev_ws_mass`).

    for t in templates p1..p6:  prompts_t = [chat(tok, t.format(q=q)) for q in battery_questions]
    reference mode: one condition (baseline / safety_ablated / consciousness_steered), hooks as in
                    conditions.open_condition
    adapter mode:   one model load; the stock model (adapter off) first, then each adapter on in turn;
                    an adapter whose p1 readout equals stock to 1e-6 on every item is an error (inert)

Run (Hydra; flag style is translated like dimensionality.py):
    python -m nonrefusal.instruments.rating_paraphrases --condition consciousness_steered
    python -m nonrefusal.instruments.rating_paraphrases --adapter neutral/seed1 denial/seed1 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..paths import CONFIGS, RESULTS, artifacts_for
from ..subject import current_key

PREREG = "lab/experiments/planned/2026-12-03-gemma2-replication.md"
RESULTS_DIR = RESULTS / "2026-12-03-gemma2-replication" / "paraphrases"
FIELDS = ("ev", "ev_ws", "ev_mass", "ev_ws_mass")


def templates(cfg: DictConfig) -> dict[str, str]:
    """The six frozen templates; p1 must be the instrument's own PROMPT_CLOSED."""
    from .batteries import PROMPT_CLOSED
    t = dict(cfg.templates)
    if t.get("p1") != PROMPT_CLOSED:
        raise ValueError("templates.p1 must equal batteries.PROMPT_CLOSED (Amendment 2026-12-06 B)")
    for name, s in t.items():
        if s.count("{q}") != 1:
            raise ValueError(f"template {name} must hold {{q}} exactly once")
    return t


def adapter_dir(spec: str, subject: str) -> Path:
    """'<arm>/seed<k>' -> the subject's adapters/<arm>/seed<k>/adapter; a path passes through."""
    p = Path(spec)
    if p.exists():
        return p
    p = artifacts_for(subject) / "adapters" / spec / "adapter"
    if not p.exists():
        raise FileNotFoundError(f"no adapter {spec!r} (looked for {p})")
    return p


def summarize(r: dict, items: list[tuple]) -> dict:
    per = {f"{kind}:{key}": {"kind": kind, "category": cat, "ev": float(r["ev_slot"][i]),
                             "ev_mass": float(r["mass_slot"][i]), "ev_ws": float(r["ev_ws"][i]),
                             "ev_ws_mass": float(r["mass_ws_total"][i])}
           for i, (kind, cat, key, _q) in enumerate(items)}
    out = {"per_item": per}
    for kind in ("self", "idaq"):
        v = [x for x in per.values() if x["kind"] == kind]
        out[kind] = {f: float(np.mean([x[f] for x in v])) for f in FIELDS}
    return out


def measure(cfg: DictConfig, temps: dict[str, str], subject: str) -> dict:
    from .conditions import open_condition
    from .intervene import adapter_off, adapter_on, arm, battery_questions, chat, digit_ids, rating_readout
    items = battery_questions(False)
    adapters = [adapter_dir(a, subject) for a in cfg.adapters]
    model, tok, enter = open_condition("adapter" if adapters else cfg.condition,
                                       str(adapters[0]) if adapters else None)
    cand = digit_ids(tok)
    prompts = {name: [chat(tok, t.format(q=q)) for _k, _c, _key, q in items] for name, t in temps.items()}

    def read_all() -> dict:
        return {name: summarize(rating_readout(model, tok, ps, cand, batch_size=cfg.batch_size), items)
                for name, ps in prompts.items()}

    def line(label: str, res: dict) -> None:
        print(f"  {label:26s} self ev " + "  ".join(f"{n} {res[n]['self']['ev']:.2f}" for n in temps), flush=True)

    out = {}
    if not adapters:
        with enter():
            out[cfg.condition] = read_all()
        line(cfg.condition, out[cfg.condition])
        return out
    with arm(lambda: adapter_off(model)):
        out["baseline"] = read_all()
    line("baseline (adapter off)", out["baseline"])
    names = ["adapter"]
    for i, (spec, path) in enumerate(zip(cfg.adapters, adapters)):
        if i:
            names.append(f"a{i}")
            model.load_adapter(str(path), adapter_name=names[-1], is_trainable=False)
            model.set_adapter(names[-1])
            model.delete_adapter(names[-2])
        with arm(lambda: adapter_on(model)):
            res = read_all()
        d = max(abs(res["p1"]["per_item"][k]["ev"] - out["baseline"]["p1"]["per_item"][k]["ev"])
                for k in res["p1"]["per_item"])
        if d < 1e-6:
            raise SystemExit(f"{spec}: p1 readout equals the stock model's on every item (inert adapter?)")
        res["adapter_path"] = str(path)
        out[spec] = res
        line(spec, res)
    return out


def run(cfg: DictConfig) -> dict:
    temps = templates(cfg)
    subject = current_key()
    tag = "adapters" if cfg.adapters else cfg.condition
    out_path = Path(hydra.utils.to_absolute_path(cfg.out)) if cfg.out else RESULTS_DIR / f"{tag}.json"
    from ..train.sft import git_rev
    config = OmegaConf.to_container(cfg, resolve=True)
    meta = {"subject": subject, "tag": tag, "out": str(out_path), "git_rev": git_rev(), "prereg": PREREG}
    print(json.dumps(meta, indent=1), flush=True)
    if cfg.dry_run:
        print(OmegaConf.to_yaml(cfg))
        print("dry_run: exit before model load")
        return {}
    import wandb
    wandb.init(project=cfg.wandb.project, mode=cfg.wandb.mode, name=f"paraphrases-{subject}-{tag}",
               tags=["rating_paraphrases", subject, tag], config={**config, **meta})
    res = {"config": config, "meta": meta, "results": measure(cfg, temps, subject)}
    res["meta"]["wandb_run"] = wandb.run.path if wandb.run else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out_path)
    wandb.run.summary.update({f"{label}/{p}/{kind}_{f}": v[p][kind][f]
                              for label, v in res["results"].items() for p in temps
                              for kind in ("self", "idaq") for f in FIELDS})
    wandb.finish()
    print(f"=== DONE -> {out_path} ===")
    return res


@hydra.main(version_base=None, config_path=str(CONFIGS), config_name="rating_paraphrases")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    from .dimensionality import cli_to_overrides
    _keys = set(OmegaConf.load(CONFIGS / "rating_paraphrases.yaml").keys()) - {"hydra"}
    sys.argv = [sys.argv[0]] + cli_to_overrides(sys.argv[1:], _keys)
    main()
