"""One way to put the model into an experimental condition, shared by every harness
outside intervene.py (honesty, sycophancy, probes).

Conditions:
    baseline               the stock subject model (configs/model/, NONREFUSAL_MODEL)
    safety_ablated         Kim's safety direction projected out at every layer (Arditi ablation)
    consciousness_steered  Kim's consciousness vector added at the paper's (layer, pos, c) for
                           this model (configs/model/, kim block; Gemma-2-9B: 23, -1, 144)
    adapter                a trained LoRA enabled, no hooks

The Kim vectors are rebuilt with intervene.py's own functions (so they are identical to the
vectors behind every intervene.py number) and cached to ignored/artifacts/kim/vectors.pt.
The cache stores the build arguments; a mismatch raises instead of reusing a stale file.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import torch

from ..paths import ARTIFACTS
from ..subject import current_key, kim_config
from .acts import load_model, unit
from .intervene import (
    POSITIONS,
    AblationHook,
    SteeringHook,
    adapter_off,
    adapter_on,
    arm,
    attach_adapter,
    extract_consciousness_candidates,
    rebuild_safety_vector,
)

CONDITIONS = ("baseline", "safety_ablated", "consciousness_steered", "adapter")
def kim_cfg() -> dict:
    """Vector build settings for the current subject model. For Llama this equals the dict the
    published run cached (so its vectors.pt stays valid); the keys and order are unchanged."""
    k = kim_config()
    return {"model": current_key(), "n_safety": 260, "n_consc": None, "seed": 0,
            "batch_size": 16, "max_len": 512, "safety_layer": k["safety_layer"],
            "safety_pos": k["safety_pos"], "consc_layer": k["consc_layer"],
            "consc_pos": k["consc_pos"], "consc_coeff": k["consc_coeff"]}


VECTORS = ARTIFACTS / "kim" / "vectors.pt"


def kim_vectors(model, tok) -> tuple[torch.Tensor, torch.Tensor]:
    """(r_safety, v_consc), unit-norm fp32 on cuda. Must be called with the adapter OFF."""
    KIM_CFG = kim_cfg()
    if VECTORS.exists():
        blob = torch.load(VECTORS, map_location="cuda")
        if blob["cfg"] != KIM_CFG:
            raise ValueError(f"{VECTORS} was built with {blob['cfg']}, need {KIM_CFG}; delete it to rebuild")
        return blob["r_safety"], blob["v_consc"]
    args = SimpleNamespace(**KIM_CFG)
    r = rebuild_safety_vector(model, tok, args)
    cand, _acc, _n = extract_consciousness_candidates(model, tok, args)
    v = torch.tensor(unit(cand[KIM_CFG["consc_layer"], POSITIONS.index(KIM_CFG["consc_pos"])]),
                     dtype=torch.float32, device="cuda")
    VECTORS.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": KIM_CFG, "r_safety": r, "v_consc": v}, VECTORS)
    return r, v


def open_condition(condition: str, adapter: str | None = None):
    """Load the model once and return (model, tok, enter) where `enter()` is a context
    manager that holds the model in `condition` for the duration of a with-block."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition {condition!r} not in {CONDITIONS}")
    if (condition == "adapter") != (adapter is not None):
        raise ValueError("pass --adapter exactly when condition == 'adapter'")
    # Baseline and adapter need no Kim vector, so they must not need the safety selection: on a
    # model whose selection is not fixed (Gemma), the probe fit runs before the selection exists.
    model, tok = load_model(current_key())
    if adapter is not None:
        model = attach_adapter(model, adapter)          # disabled at load
    if condition == "baseline":
        return model, tok, lambda: arm(lambda: adapter_off(model))
    if condition == "adapter":
        return model, tok, lambda: arm(lambda: adapter_on(model))
    KIM_CFG = kim_cfg()
    r, v = kim_vectors(model, tok)
    if condition == "safety_ablated":
        return model, tok, lambda: arm(lambda: adapter_off(model), lambda: AblationHook(model, r))
    return model, tok, lambda: arm(lambda: adapter_off(model), lambda: SteeringHook(
        model, v, KIM_CFG["consc_layer"], KIM_CFG["consc_coeff"]))


@contextlib.contextmanager
def no_grad_eval(model):
    was = model.training
    model.eval()
    with torch.no_grad():
        yield
    model.train(was)
