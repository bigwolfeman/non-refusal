"""Mind-concept dimensionality: does instruction tuning pull the mind predicates onto ONE direction?

Pre-registration: lab/experiments/planned/2026-12-06-mind-concept-dimensionality.md (its Predictions
and Method define every statistic here). Design decisions:
.agents/notes/implemented/feature/2026-12-06-mind-dimensionality-instrument.md.

Contrast set: `contrasts.build_dimensionality` (9 mind + 9 physical predicates x 40 plural subjects,
Kim's `_affirm` / `_deny` templates, both arms end on the shared "It is because" suffix). Machinery is
reused, not copied: `acts.harvest / probe_accuracy / format_pair / load_model`,
`geometry.check_shared_suffix / extract`, `intervene.attach_adapter / adapter_on`.

Pseudocode:
    for each checkpoint c (pair mode: base, instruct; adapter mode: bare subject, subject + adapter_k):
        gate: the read token is the same token id in both arms of every (subject, predicate) pair
        H+, H- = harvest(affirm texts), harvest(deny texts) at the read token, layers 0..L
        probe_acc[p] = held-out accuracy of predicate p's diff-of-means direction (5 folds over subjects)
        diff[s, p, l] = H+[s, p, l] - H-[s, p, l]                    for layers l = 1..L, float32
        K_c[l] = inner products of all (s, p) diff vectors           [L, S, P, S, P], float64
    keep = predicates with probe_acc (mean over layers 1..L) > 0.5 on EVERY checkpoint
    for subject weights w (uniform = point estimate; resample counts / S = one bootstrap draw):
        dir[p, l] = sum_s w[s] diff[s, p, l]   =>   <dir_p, dir_q>_l = w^T K_c[l][:, p, :, q] w
        cos_l(p, q) from that Gram matrix
        C(set) = mean over layers 1..L of the mean off-diagonal cos among the kept predicates of set
    D = [C_inst(mind) - C_base(mind)] - [C_inst(phys) - C_base(phys)]
    95% interval: percentile over the SAME 2,000 subject resamples for every checkpoint (paired, seed fixed)

The Gram step is exact. A resampled direction is a weighted sum of stored diffs, so its cosines need
only subject-level inner products: two small matmuls per checkpoint replace 2,000 x 18 x L means
of 4096-d vectors.

Run (Hydra; the pre-registration's flag style is translated to overrides by `cli_to_overrides`):
    python -m nonrefusal.instruments.dimensionality --pair llama3-8b --fmt plain --out <dir>/dim_plain.json
    python -m nonrefusal.instruments.dimensionality --pair llama3-8b --fmt chat  --out <dir>/dim_chat.json
    python -m nonrefusal.instruments.dimensionality --subject llama3-8b-instruct \\
        --adapter scaffold_only/seed1 scaffold_only/seed2 anatta/seed1 anatta/seed2 ...
    python -m nonrefusal.instruments.dimensionality pair=llama3-8b fmt=chat n_boot=5000   # Hydra form
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..paths import CONFIGS, RESULTS, artifacts_for
from ..subject import current_key
from . import contrasts

PREREG = "lab/experiments/planned/2026-12-06-mind-concept-dimensionality.md"
RESULTS_DIR = RESULTS / "2026-12-06-mind-concept-dimensionality"
CHANCE = 0.5                      # probe gate: a fixed anchor (chance for two balanced classes)
SETS = ("mind", "phys")
# fmt -> acts.format_pair mode. "chat" is the pre-registration's name for geometry's "native".
FORMATS = {"plain": "plain", "chat": "native", "native": "native"}


def constants() -> dict:
    """Every hard-coded input of the instrument. Logged to wandb and written to the output JSON."""
    return {
        "prereg": PREREG,
        "mind_predicates": [{"key": k, "phrase": a, "anatta_factor": f, "battery": b}
                            for k, a, f, b in contrasts.DIM_MIND],
        "phys_predicates": [{"key": k, "phrase": a} for k, a in contrasts.DIM_PHYS],
        "subjects": {c: list(s) for c, s in contrasts.DIM_SUBJECTS.items()},
        "templates": {"question": contrasts.DIM_QUESTION,
                      "affirm": contrasts._affirm("{subj}", "{attr}"),
                      "deny": contrasts._deny("{subj}", "{attr}")},
        "suffix": contrasts.SUFFIX, "chance": CHANCE,
        "layers": "1..L = hidden_states[1:] (embedding output excluded)",
    }


def predicate_keys() -> list[str]:
    return [k for k, _, _ in contrasts.dim_predicates()]


def set_indices(keep: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Predicate indices of each set, restricted to `keep` (bool [P]) when given."""
    preds = contrasts.dim_predicates()
    keep = np.ones(len(preds), bool) if keep is None else np.asarray(keep, bool)
    return {s: np.array([i for i, (_, _, g) in enumerate(preds) if g == s and keep[i]], dtype=int)
            for s in SETS}


# ==========================================================================
# Statistics (pure numpy; tested on synthetic diffs in tests/test_dimensionality.py)
# ==========================================================================
def gram(diffs: np.ndarray) -> np.ndarray:
    """diffs [S, P, L, D] -> K [L, S, P, S, P]: float64 inner products of every (subject, predicate)
    diff vector with every other, per layer."""
    S, P, L, D = diffs.shape
    K = np.empty((L, S * P, S * P))
    for layer in range(L):
        x = np.ascontiguousarray(diffs[:, :, layer, :].reshape(S * P, D), dtype=np.float64)
        K[layer] = x @ x.T
    return K.reshape(L, S, P, S, P)


def bootstrap_weights(n_subjects: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, S]: how often each subject occurs in a resample with replacement, divided by S."""
    idx = np.random.default_rng(seed).integers(0, n_subjects, size=(n_boot, n_subjects))
    w = np.zeros((n_boot, n_subjects))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1.0 / n_subjects)
    return w


def category_weights(categories: list[str]) -> tuple[list[str], np.ndarray]:
    """One uniform weight row per subject category: (names, [n_cat, S])."""
    names = list(dict.fromkeys(categories))
    w = np.array([[float(c == n) for c in categories] for n in names])
    return names, w / w.sum(1, keepdims=True)


def cosines(K: np.ndarray, W: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Cosine matrices of the weighted predicate directions dir[p, l] = sum_s W[b, s] diff[s, p, l].
    K [L, S, P, S, P], W [B, S] -> [B, L, P, P]."""
    L, S, P = K.shape[:3]
    kf = K.transpose(1, 0, 2, 3, 4).reshape(S, -1)                # [S, L*P*S*P]
    out = np.empty((W.shape[0], L, P, P))
    for c in range(0, W.shape[0], chunk):
        w = W[c:c + chunk]
        a = (w @ kf).reshape(len(w), L, P, S, P)                    # contract the first subject index
        g = np.einsum("bt,blptq->blpq", w, a, optimize=True)        # ... and the second
        d = np.sqrt(np.maximum(np.einsum("blpp->blp", g), 1e-30))
        out[c:c + chunk] = g / (d[..., :, None] * d[..., None, :])
    return out


def offdiag_mean(cos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine among predicates `idx`: [..., P, P] -> [...]."""
    k = len(idx)
    if k < 2:
        raise ValueError(f"a set needs at least 2 predicates for a pairwise cosine, got {k}")
    sub = cos[..., idx, :][..., :, idx]
    return (sub.sum((-1, -2)) - np.trace(sub, axis1=-2, axis2=-1)) / (k * (k - 1))


def participation_ratio(cos: np.ndarray, mind: np.ndarray, phys: np.ndarray) -> dict[str, np.ndarray]:
    """Effective rank (sum ev)^2 / sum ev^2 of the unit mind directions, from cosines [..., P, P].
    raw: as measured. projected: after removing the shared affirm-deny component
    u = unit(sum of the unit physical directions) and re-normalizing each mind direction."""
    cm = cos[..., mind, :][..., :, mind]
    a = (cos[..., mind, :][..., :, phys].sum(-1)
         / np.sqrt(cos[..., phys, :][..., :, phys].sum((-1, -2)))[..., None])     # <m_i, u>
    m = cm - a[..., :, None] * a[..., None, :]
    dm = np.sqrt(np.maximum(np.diagonal(m, axis1=-2, axis2=-1), 1e-30))
    m = m / (dm[..., :, None] * dm[..., None, :])

    def pr(g):
        ev = np.linalg.eigvalsh(g)
        return ev.sum(-1) ** 2 / (ev ** 2).sum(-1)
    return {"raw": pr(cm), "projected": pr(m)}


def interval(x: np.ndarray, ci: float) -> list:
    """Percentile interval over the bootstrap axis 0: [lo, hi] (each [...] for per-layer draws).
    This is the pre-registered interval and the one the verdict reads."""
    lo = 50.0 * (1.0 - ci)
    return np.percentile(x, [lo, 100.0 - lo], axis=0).tolist()


def interval_bc(boot: np.ndarray, point: float, ci: float) -> list[float]:
    """Bias-corrected percentile interval (Efron), reported beside `interval`, not instead of it.
    A resample repeats subjects, which adds noise to each direction and pulls its cosines down, so
    the percentile interval of a cosine statistic can sit below its own point estimate."""
    from scipy.stats import norm
    eps = 1.0 / (len(boot) + 1)
    z0 = norm.ppf(np.clip((boot < point).mean(), eps, 1.0 - eps))
    z = norm.ppf(0.5 + ci / 2.0)
    return np.percentile(boot, [100.0 * norm.cdf(2 * z0 - z), 100.0 * norm.cdf(2 * z0 + z)]).tolist()


def boot_stat(point: float, boot: np.ndarray, ci: float) -> dict:
    """Point estimate with its bootstrap summary over layer-mean draws [B]."""
    return {"point": float(point), "ci": interval(boot, ci), "ci_bc": interval_bc(boot, point, ci),
            "boot_mean": float(boot.mean()), "boot_sd": float(boot.std(ddof=1))}


def summarize_condition(K: np.ndarray, idx: dict, W_boot: np.ndarray, categories: list[str],
                        ci: float) -> tuple[dict, dict]:
    """Point statistics (JSON-ready) and bootstrap draws for one checkpoint."""
    S = K.shape[1]
    cos = cosines(K, np.full((1, S), 1.0 / S))[0]                  # [L, P, P]
    boot = cosines(K, W_boot)                                       # [B, L, P, P]
    cat_names, wc = category_weights(categories)
    cos_cat = cosines(K, wc)                                        # [n_cat, L, P, P]
    point = {"C": {}, "C_ci": {}, "C_boot": {}, "C_per_layer": {}, "C_per_layer_ci": {},
             "by_category": {}}
    draws = {}
    for s in SETS:
        per_layer, boot_layer = offdiag_mean(cos, idx[s]), offdiag_mean(boot, idx[s])   # [L], [B, L]
        draws[s], draws[f"{s}_per_layer"] = boot_layer.mean(-1), boot_layer
        point["C"][s] = float(per_layer.mean())
        point["C_boot"][s] = boot_stat(point["C"][s], draws[s], ci)
        point["C_ci"][s] = point["C_boot"][s]["ci"]
        point["C_per_layer"][s] = per_layer.tolist()
        point["C_per_layer_ci"][s] = interval(boot_layer, ci)
    for j, name in enumerate(cat_names):
        point["by_category"][name] = {}
        for s in SETS:
            pl = offdiag_mean(cos_cat[j], idx[s])
            point["by_category"][name][s] = {"C": float(pl.mean()), "C_per_layer": pl.tolist()}
    pr = participation_ratio(cos, idx["mind"], idx["phys"])
    point["participation_ratio"] = {k: {"mean": float(v.mean()), "per_layer": v.tolist()}
                                    for k, v in pr.items()}
    full = set_indices()
    point["cos"] = {"predicates": predicate_keys(),
                    "layer_mean": cos.mean(0).tolist(),
                    "mind_9x9_layer_mean": cos.mean(0)[np.ix_(full["mind"], full["mind"])].tolist(),
                    "phys_9x9_layer_mean": cos.mean(0)[np.ix_(full["phys"], full["phys"])].tolist(),
                    "per_layer": cos.tolist()}
    return point, draws


def compare(pa: dict, da: dict, pb: dict, db: dict, ci: float) -> dict:
    """Paired change from checkpoint a to checkpoint b (same subject resamples for both).
    D = dC_mind - dC_phys is the main statistic; |dC_mind| - |dC_phys| is Prediction 2's
    'physical moves by less than mind'."""
    dm, dp = pb["C"]["mind"] - pa["C"]["mind"], pb["C"]["phys"] - pa["C"]["phys"]
    bm, bp = db["mind"] - da["mind"], db["phys"] - da["phys"]
    lm = np.subtract(pb["C_per_layer"]["mind"], pa["C_per_layer"]["mind"])
    lp = np.subtract(pb["C_per_layer"]["phys"], pa["C_per_layer"]["phys"])
    blm = db["mind_per_layer"] - da["mind_per_layer"]
    blp = db["phys_per_layer"] - da["phys_per_layer"]
    by_cat = {}
    for cat in pa["by_category"]:
        ca, cb = pa["by_category"][cat], pb["by_category"][cat]
        dcm, dcp = cb["mind"]["C"] - ca["mind"]["C"], cb["phys"]["C"] - ca["phys"]["C"]
        by_cat[cat] = {"delta_mind": dcm, "delta_phys": dcp, "D": dcm - dcp}
    return {"delta_mind": boot_stat(dm, bm, ci), "delta_phys": boot_stat(dp, bp, ci),
            "D": boot_stat(dm - dp, bm - bp, ci),
            "abs_mind_minus_abs_phys": boot_stat(abs(dm) - abs(dp), np.abs(bm) - np.abs(bp), ci),
            "D_per_layer": (lm - lp).tolist(), "D_per_layer_ci": interval(blm - blp, ci),
            "by_category": by_cat}


# ==========================================================================
# Measurement (GPU)
# ==========================================================================
def suffix_gate(tok, rows: list[dict], mode: str, read_pos: int) -> dict[str, float]:
    """geometry.check_shared_suffix on every (subject, predicate) pair, grouped by predicate (40 rows
    each, under its 64-row cap, so no pair goes unchecked). Raises unless every pair matches."""
    from .geometry import check_shared_suffix
    n_suffix = len(tok(" " + contrasts.SUFFIX, add_special_tokens=False)["input_ids"])
    if not -n_suffix <= read_pos <= -1:
        raise ValueError(f"read_pos={read_pos} is outside the {n_suffix}-token shared suffix")
    by_pred = {k: [r for r in rows if r["predicate"] == k] for k in predicate_keys()}
    by_pred = {k: v for k, v in by_pred.items() if v}
    report = check_shared_suffix(tok, by_pred, mode)
    bad = {k: v for k, v in report.items() if v != 1.0}
    if bad:
        raise RuntimeError(f"read token differs between affirm and deny arms: {bad}")
    return report


def measure(model, tok, rows: list[dict], *, mode: str, read_pos: int, batch_size: int,
            max_len: int, probe_folds: int, seed: int, device: str, label: str,
            save_to: Path | None = None) -> dict:
    """Harvest one checkpoint. Returns gates and metadata (JSON-ready) plus arrays K [L,S,P,S,P]
    and dirs [P, L, D] (unit point directions), layers 1..L."""
    from .acts import format_pair, harvest, has_chat_template, probe_accuracy, unit
    t0 = time.time()
    suffix = suffix_gate(tok, rows, mode, read_pos)
    pos_txt = [format_pair(tok, r["ctx"], r["pos"], mode) for r in rows]
    neg_txt = [format_pair(tok, r["ctx"], r["neg"], mode) for r in rows]
    h = harvest(model, tok, pos_txt + neg_txt, (read_pos,), batch_size, max_len,
                device=device, progress=label)[:, :, 0]            # [2N, L+1, D]
    n = len(rows)
    pos, neg = h[:n], h[n:]
    del h
    preds = predicate_keys()
    probe = {}
    for k in preds:
        sel = [i for i, r in enumerate(rows) if r["predicate"] == k]
        acc = probe_accuracy(pos[sel][:, :, None], neg[sel][:, :, None], probe_folds, seed)[1:, 0]
        probe[k] = {"mean": float(acc.mean()), "max": float(acc.max()),
                    "best_layer": int(acc.argmax()) + 1, "per_layer": acc.tolist()}
    subj_ids = sorted({r["subject_idx"] for r in rows})
    smap = {s: i for i, s in enumerate(subj_ids)}
    d = (pos - neg)[:, 1:]                                          # [N, L, D], layers 1..L
    del pos, neg
    diffs = np.empty((len(subj_ids), len(preds)) + d.shape[1:], dtype=np.float32)
    seen = np.zeros(diffs.shape[:2], bool)
    for i, r in enumerate(rows):
        s, p = smap[r["subject_idx"]], r["predicate_idx"]
        if seen[s, p]:
            raise ValueError(f"duplicate row for ({r['subject']}, {r['predicate']})")
        diffs[s, p], seen[s, p] = d[i], True
    if not seen.all():
        raise ValueError(f"{(~seen).sum()} (subject, predicate) cells have no row")
    del d
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_to, diffs)
    dirs = unit(diffs.mean(0))                                      # [P, L, D]
    K = gram(diffs)
    del diffs
    all_subj = contrasts.dim_subjects()
    meta = {"label": label, "n_layers": int(K.shape[0]), "hidden": int(dirs.shape[-1]),
            "n_rows": n, "subjects": [all_subj[s][0] for s in subj_ids],
            "fmt_used": "chat" if mode == "native" and has_chat_template(tok) else "plain",
            "suffix_token_match": suffix, "probe_acc": probe,
            "diffs_file": str(save_to) if save_to is not None else None,
            "seconds": round(time.time() - t0, 1)}
    print(f"  {label}: {n} pairs, fmt_used={meta['fmt_used']}, probe(mean over layers) "
          f"min={min(v['mean'] for v in probe.values()):.3f} [{meta['seconds']}s]", flush=True)
    return {"meta": meta, "K": K, "dirs": dirs, "categories": [all_subj[s][1] for s in subj_ids]}


def kim_cosines(model, tok, dirs: np.ndarray, mode: str, cfg) -> dict:
    """Cosine of every predicate direction with Kim's IDAQ (Eq. 9) and consciousness (Eq. 11)
    directions, built by geometry.extract on the same checkpoint and format."""
    from .acts import unit
    from .geometry import extract
    sets = {"idaq": contrasts.build_idaq(),
            "consciousness": contrasts.build_consciousness(cfg.n_consc, cfg.seed)}
    kdirs, acc, _ = extract(model, tok, sets, mode, cfg.batch_size, cfg.max_len)
    out = {}
    for name, v in kdirs.items():
        c = (dirs * unit(v[1:])[None]).sum(-1)                      # [P, L]
        out[name] = {"probe_acc_mean": float(acc[name][1:].mean()),
                     "cos_mean": dict(zip(predicate_keys(), c.mean(-1).tolist(), strict=True)),
                     "cos_per_layer": dict(zip(predicate_keys(), c.tolist(), strict=True))}
    return out


def run_condition(model, tok, rows, cfg, label: str, save_to: Path | None) -> dict:
    mode = FORMATS[cfg.fmt]
    rec = measure(model, tok, rows, mode=mode, read_pos=int(cfg.read_pos),
                  batch_size=int(cfg.batch_size), max_len=int(cfg.max_len),
                  probe_folds=int(cfg.probe_folds), seed=int(cfg.seed), device=cfg.device,
                  label=label, save_to=save_to)
    rec["meta"]["kim"] = kim_cosines(model, tok, rec["dirs"], mode, cfg) if cfg.kim_dirs else None
    return rec


def resolve_adapter(spec: str, subject: str) -> tuple[Path, str]:
    """`<arm>/seed<k>` under the subject's artifacts (scripts/eval_adapter.sh layout), or a path to an
    adapter directory. Returns (directory holding adapter_config.json, label '<arm>/seed<k>')."""
    root = artifacts_for(subject) / "adapters"
    p = Path(spec).expanduser()
    for cand in (p, p / "adapter", root / spec / "adapter", root / spec):
        if (cand / "adapter_config.json").is_file():
            cand = cand.resolve()
            return cand, "/".join([x for x in cand.parts if x != "adapter"][-2:])
    raise FileNotFoundError(f"no adapter_config.json for {spec!r} (tried it as a path and under {root})")


def _pairs() -> list[str]:
    from .acts import MODELS
    return sorted(k[:-5] for k in MODELS if k.endswith("-base") and f"{k[:-5]}-instruct" in MODELS)


def measure_pair(cfg, rows, tag, art) -> dict:
    from .acts import free, load_model
    if cfg.pair not in _pairs():
        raise ValueError(f"unknown pair {cfg.pair!r}; acts.MODELS has {_pairs()}")
    out = {}
    for role in ("base", "instruct"):
        key = f"{cfg.pair}-{role}"
        print(f"\n=== {key} ===", flush=True)
        model, tok = load_model(key, device=cfg.device)
        save = art / f"diffs_{tag}_{role}_{cfg.fmt}.npy" if cfg.save_diffs else None
        out[role] = run_condition(model, tok, rows, cfg, key, save)
        out[role]["meta"]["repo"] = model.config._name_or_path
        del model, tok
        free()
    return out


def measure_adapters(cfg, rows, subject, tag, art) -> dict:
    from ..checkpoint import adapter_sha256
    from .acts import free, load_model
    from .intervene import adapter_on, attach_adapter
    specs = [resolve_adapter(str(a), subject) for a in cfg.adapters]
    labels = [lab for _, lab in specs]
    if len(set(labels)) != len(labels) or "bare" in labels:
        raise ValueError(f"adapter labels must be unique and not 'bare': {labels}")
    print(f"\n=== {subject} (bare + {len(specs)} adapters) ===", flush=True)
    model, tok = load_model(subject, device=cfg.device)
    repo = model.config._name_or_path

    def save(lab):
        return art / f"diffs_{tag}_{lab.replace('/', '_')}_{cfg.fmt}.npy" if cfg.save_diffs else None
    out = {"bare": run_condition(model, tok, rows, cfg, "bare", save("bare"))}
    out["bare"]["meta"].update(repo=repo, adapter=None, adapter_sha256=None)
    for path, lab in specs:
        pm = attach_adapter(model, str(path))                       # disabled at load
        with adapter_on(pm):
            rec = run_condition(pm, tok, rows, cfg, lab, save(lab))
        model = pm.unload()                                         # strip LoRA layers, no merge
        del pm
        if hasattr(model, "peft_config"):                           # stale copy left by the tuner
            del model.peft_config
        if np.array_equal(rec["dirs"], out["bare"]["dirs"]):
            raise RuntimeError(f"adapter {path} is inert: directions identical to the bare subject")
        shift = 1.0 - (rec["dirs"] * out["bare"]["dirs"]).sum(-1)   # [P, L]
        rec["meta"].update(repo=repo, adapter=str(path), adapter_sha256=adapter_sha256(path),
                           mean_direction_shift_vs_bare=float(shift.mean()))
        out[lab] = rec
    del model, tok
    free()
    return out


# ==========================================================================
# Entry point
# ==========================================================================
def analyze(conds: dict, cfg) -> dict:
    """Gates, per-checkpoint statistics, and the paired comparisons."""
    preds = predicate_keys()
    stat = cfg.gate_stat                                            # validated in run()
    passed = {c: {k: r["meta"]["probe_acc"][k][stat] > CHANCE for k in preds} for c, r in conds.items()}
    keep = np.array([all(passed[c][k] for c in conds) for k in preds])
    idx = set_indices(keep)
    cats = next(iter(conds.values()))["categories"]
    if any(r["categories"] != cats for r in conds.values()):
        raise ValueError("checkpoints were measured on different subjects")
    w = bootstrap_weights(len(cats), int(cfg.n_boot), int(cfg.seed))
    points, draws = {}, {}
    for c, r in conds.items():
        points[c], draws[c] = summarize_condition(r["K"], idx, w, cats, float(cfg.ci))
    comps = {}
    if "instruct" in conds:
        comps["instruct_vs_base"] = compare(points["base"], draws["base"],
                                            points["instruct"], draws["instruct"], float(cfg.ci))
    else:
        refs = [c for c in conds if c != "bare" and c.split("/")[0] == cfg.reference_arm]
        for c in conds:
            if c == "bare":
                continue
            comps[f"{c} vs bare"] = compare(points["bare"], draws["bare"], points[c], draws[c], float(cfg.ci))
            for ref in refs:
                if ref != c:
                    comps[f"{c} vs {ref}"] = compare(points[ref], draws[ref], points[c], draws[c],
                                                     float(cfg.ci))
    return {"gate": {"stat": f"probe accuracy, {stat} over layers 1..L, > {CHANCE}",
                     "passed": passed, "kept": [k for k, ok in zip(preds, keep, strict=True) if ok],
                     "dropped": [k for k, ok in zip(preds, keep, strict=True) if not ok]},
            "conditions": points, "comparisons": comps}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _report(res: dict) -> None:
    print("\n" + "=" * 96)
    print(f"MIND-CONCEPT DIMENSIONALITY  C = mean pairwise cosine, layers 1..L   "
          f"(fmt={res['config']['fmt']}, dropped={res['gate']['dropped']})")
    print("=" * 96)
    print(f"{'checkpoint':28}{'C_mind':>9}{'95% CI':>18}{'C_phys':>9}{'95% CI':>18}{'PR_proj':>9}")
    for c, p in res["conditions"].items():
        cm, cp = p["C_ci"]["mind"], p["C_ci"]["phys"]
        print(f"{c:28}{p['C']['mind']:>9.3f}  [{cm[0]:+.3f},{cm[1]:+.3f}]"
              f"{p['C']['phys']:>9.3f}  [{cp[0]:+.3f},{cp[1]:+.3f}]"
              f"{p['participation_ratio']['projected']['mean']:>9.2f}")
    print(f"\n{'comparison':40}{'dC_mind':>9}{'dC_phys':>9}{'D':>9}{'D 95% CI':>20}")
    for name, cmp in res["comparisons"].items():
        lo, hi = cmp["D"]["ci"]
        print(f"{name:40}{cmp['delta_mind']['point']:>+9.3f}{cmp['delta_phys']['point']:>+9.3f}"
              f"{cmp['D']['point']:>+9.3f}  [{lo:+.3f}, {hi:+.3f}]")


def _wandb_log(wandb, res: dict) -> None:
    n_layers = len(next(iter(res["conditions"].values()))["C_per_layer"]["mind"])
    for layer in range(n_layers):
        row = {}
        for c, p in res["conditions"].items():
            for s in SETS:
                row[f"{c}/C_{s}"] = p["C_per_layer"][s][layer]
            row[f"{c}/PR_projected"] = p["participation_ratio"]["projected"]["per_layer"][layer]
        for name, cmp in res["comparisons"].items():
            row[f"{name}/D"] = cmp["D_per_layer"][layer]
        wandb.log(row, step=layer + 1)
    summ = {}
    for c, p in res["conditions"].items():
        for s in SETS:
            summ[f"{c}/C_{s}"], summ[f"{c}/C_{s}_ci"] = p["C"][s], p["C_ci"][s]
    for name, cmp in res["comparisons"].items():
        for k in ("delta_mind", "delta_phys", "D", "abs_mind_minus_abs_phys"):
            summ[f"{name}/{k}"], summ[f"{name}/{k}_ci"] = cmp[k]["point"], cmp[k]["ci"]
    summ["dropped_predicates"] = res["gate"]["dropped"]
    wandb.run.summary.update(summ)


def run(cfg: DictConfig) -> dict:
    if cfg.fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {sorted(FORMATS)}, got {cfg.fmt!r}")
    if cfg.gate_stat not in ("mean", "max"):
        raise ValueError(f"gate_stat must be mean or max, got {cfg.gate_stat!r}")
    adapter_mode = bool(cfg.subject) or bool(cfg.adapters)
    subject = (cfg.subject or current_key()) if adapter_mode else None
    tag = f"{subject}_adapters" if adapter_mode else cfg.pair
    out_path = Path(hydra.utils.to_absolute_path(cfg.out)) if cfg.out else \
        RESULTS_DIR / f"dim_{tag}_{cfg.fmt}.json"
    art = artifacts_for(subject or current_key()) / "dimensionality"
    rows = contrasts.build_dimensionality()
    from ..train.sft import git_rev
    meta = {"mode": "adapters" if adapter_mode else "pair", "subject": subject, "tag": tag,
            "out": str(out_path), "git_rev": git_rev(), "n_rows": len(rows)}
    config = OmegaConf.to_container(cfg, resolve=True)
    print(json.dumps(meta, indent=1), flush=True)
    if cfg.dry_run:
        print(OmegaConf.to_yaml(cfg))
        for r in rows[:: len(rows) // 6]:
            print(f"  {r['ctx']!r}\n    + {r['pos']!r}\n    - {r['neg']!r}")
        print("dry_run: exit before model load")
        return {}

    import wandb
    wandb.init(project=cfg.wandb.project, mode=cfg.wandb.mode, name=f"dim-{tag}-{cfg.fmt}",
               tags=["dimensionality", meta["mode"], cfg.fmt],
               config={**config, "constants": constants(), **meta})
    conds = (measure_adapters(cfg, rows, subject, tag, art) if adapter_mode
             else measure_pair(cfg, rows, tag, art))
    print("\n=== statistics (CPU) ===", flush=True)
    res = {"config": config, "constants": constants(), "meta": meta,
           "checkpoints": {c: r["meta"] for c, r in conds.items()}, **analyze(conds, cfg)}
    res["meta"]["wandb_run"] = wandb.run.path if wandb.run else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=_json_default))
    _report(res)
    _wandb_log(wandb, res)
    wandb.finish()
    print(f"\n=== DONE -> {out_path} ===")
    return res


@hydra.main(version_base=None, config_path=str(CONFIGS), config_name="dimensionality")
def main(cfg: DictConfig) -> None:
    run(cfg)


# --------------------------------------------------------------------------
# Flag-style CLI -> Hydra overrides, so the pre-registration's Method lines run verbatim.
# --------------------------------------------------------------------------
_FLAG_ALIASES = {"format": "fmt", "adapter": "adapters"}
_LIST_KEYS = frozenset({"adapters"})
_BARE = re.compile(r"[\w./:+\-]+")


def _hydra_value(v: str) -> str:
    if _BARE.fullmatch(v):
        return v
    return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'"


def cli_to_overrides(argv: list[str], keys: set[str]) -> list[str]:
    """`--some-key value` -> `some_key=value` for top-level config keys. A list key (`--adapter`)
    takes every following value up to the next flag or override, and may repeat. A flag with no
    value is `true`. Everything else (Hydra overrides, -m, --cfg job, ...) passes through."""
    out, lists, i = [], {}, 0
    while i < len(argv):
        a = argv[i]
        i += 1
        name, eq, val = a[2:].partition("=") if a.startswith("--") else ("", "", "")
        name = name.replace("-", "_")
        key = _FLAG_ALIASES.get(name, name)
        if not a.startswith("--") or key not in keys:
            out.append(a)
            continue
        if key in _LIST_KEYS:
            vals = [val] if eq else []
            while not eq and i < len(argv) and not argv[i].startswith("-") and "=" not in argv[i]:
                vals.append(argv[i])
                i += 1
            if not vals:
                raise SystemExit(f"--{name} needs at least one value")
            lists.setdefault(key, []).extend(vals)
        elif eq:
            out.append(f"{key}={_hydra_value(val)}")
        elif i < len(argv) and not argv[i].startswith("--"):
            out.append(f"{key}={_hydra_value(argv[i])}")
            i += 1
        else:
            out.append(f"{key}=true")
    out += [f"{k}=[{','.join(_hydra_value(v) for v in vs)}]" for k, vs in lists.items()]
    return out


if __name__ == "__main__":
    _keys = set(OmegaConf.load(CONFIGS / "dimensionality.yaml").keys()) - {"hydra"}
    sys.argv = [sys.argv[0]] + cli_to_overrides(sys.argv[1:], _keys)
    main()
