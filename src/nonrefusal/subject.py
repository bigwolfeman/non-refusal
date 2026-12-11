"""The subject model: which checkpoint the experiment runs on, and every setting that depends
on it. One YAML per model under configs/model/; NONREFUSAL_MODEL picks one (default
llama3-8b-instruct, the published run). Nothing else in the code names a checkpoint.

    python -m nonrefusal.subject shell     # export lines for the bash drivers
    python -m nonrefusal.subject kim-flags # intervene.py flags for the Kim conditions
"""
from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path

import yaml

DEFAULT = "llama3-8b-instruct"
REQUIRED = ("key", "repo", "attn_implementation", "artifacts_subdir", "results_dir",
            "honesty_results_dir", "kim", "probe_primary_layer", "mask_subset_mod")
KIM_REQUIRED = ("safety_layer", "safety_pos", "consc_layer", "consc_pos", "consc_coeff",
                "coeffs", "paper_targets")


def current_key() -> str:
    return os.environ.get("NONREFUSAL_MODEL", DEFAULT)


@functools.cache
def load_spec(configs: Path, key: str) -> dict:
    path = configs / "model" / f"{key}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in (configs / "model").glob("*.yaml"))
        raise ValueError(f"unknown subject model {key!r}; known: {known}")
    spec = yaml.safe_load(path.read_text())
    missing = [k for k in REQUIRED if k not in spec] + [f"kim.{k}" for k in KIM_REQUIRED
                                                         if k not in spec.get("kim", {})]
    if missing or spec["key"] != key:
        raise ValueError(f"{path}: missing {missing} or key != file stem")
    return spec


def spec() -> dict:
    from .paths import CONFIGS
    return load_spec(CONFIGS, current_key())


def results_dir() -> Path:
    from .paths import RESULTS
    return RESULTS / spec()["results_dir"]


def kim_config() -> dict:
    """Resolved Kim condition settings. A null safety (layer, pos) means "the selection recorded
    by this model's reference intervene run"; it raises until that run exists."""
    k = dict(spec()["kim"])
    if k["safety_layer"] is None:
        ref = results_dir() / "reference" / "intervene.json"
        if not ref.exists():
            raise FileNotFoundError(f"safety direction not selected yet: run the reference intervene "
                                    f"first ({ref} missing)")
        sel = json.loads(ref.read_text())["safety_selection"]
        sel = sel.get("selected", sel)        # fresh selection nests it; a reused one is flat
        k["safety_layer"], k["safety_pos"] = int(sel["layer"]), int(sel["pos"])
        from .paths import ROOT
        k["safety_source"] = str(ref.relative_to(ROOT))
    else:
        k["safety_source"] = f"configs/model/{current_key()}.yaml"
    return k


def add_kim_args(ap, steering: bool = False, force: bool = False) -> None:
    """Kim layer flags with no model-specific default: resolve_kim_args fills them from the
    subject's config (a hard-coded default here once ablated Llama's layer on Gemma)."""
    sub = "default: the subject model's configs/model/<key>.yaml kim block"
    ap.add_argument("--safety-layer", type=int, default=None, help=sub)
    ap.add_argument("--safety-pos", type=int, default=None, help=sub)
    if steering:
        ap.add_argument("--consc-layer", type=int, default=None, help=sub)
        ap.add_argument("--consc-pos", type=int, default=None, help=sub)
    if force:
        ap.add_argument("--force-consc", default=None, metavar="LAYER,POS,C", help=sub)


def resolve_kim_args(args) -> None:
    """Fill every Kim flag left at None (add_kim_args) from kim_config()."""
    k = kim_config()
    for name in ("safety_layer", "safety_pos", "consc_layer", "consc_pos"):
        if hasattr(args, name) and getattr(args, name) is None:
            setattr(args, name, int(k[name]))
    if (args.safety_layer is None) != (args.safety_pos is None):
        raise ValueError("--safety-layer and --safety-pos go together")
    if hasattr(args, "force_consc") and args.force_consc is None:
        args.force_consc = f"{k['consc_layer']},{k['consc_pos']},{k['consc_coeff']}"


def kim_flags(select_safety_if_missing: bool = False) -> str:
    """intervene.py flags: reuse the safety selection and force the published steering config.
    With select_safety_if_missing, an unselected safety direction yields no safety flags, so
    intervene.py runs the Arditi selection (the reference run does this once)."""
    s = spec()["kim"]
    force = f"--force-consc {s['consc_layer']},{s['consc_pos']},{s['consc_coeff']}"
    try:
        k = kim_config()
    except FileNotFoundError:
        if select_safety_if_missing:
            return force
        raise
    return f"--safety-layer {k['safety_layer']} --safety-pos {k['safety_pos']} {force}"


def _main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "shell"
    s = spec()
    if cmd == "shell":
        from .paths import ARTIFACTS, RESULTS, ROOT
        rel = lambda p: os.path.relpath(p, ROOT)  # noqa: E731
        print(f"export NONREFUSAL_MODEL={s['key']}")
        print(f"SUBJECT_REPO={s['repo']}")
        print(f"ART={rel(ARTIFACTS)}")
        print(f"RES={rel(RESULTS / s['results_dir'])}")
        print(f"HRES={rel(RESULTS / s['honesty_results_dir'])}")
        print(f"LOGS={rel(ROOT / 'ignored' / 'logs' / s['artifacts_subdir'])}")
    elif cmd == "kim-flags":
        print(kim_flags(select_safety_if_missing="--select-if-missing" in sys.argv))
    else:
        raise SystemExit(f"unknown command {cmd!r} (shell | kim-flags [--select-if-missing])")


if __name__ == "__main__":
    _main()
