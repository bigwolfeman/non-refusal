"""Single source of truth for repository paths. Every module imports from here;
no module computes its own root from __file__ depth."""
from pathlib import Path

from .subject import current_key, load_spec

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KIM_DATA = DATA / "kim"
BENCH_DATA = DATA / "benchmark"
SELFMODEL_DATA = DATA / "selfmodel"
SCAFFOLD_DATA = DATA / "scaffold"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "lab" / "experiments" / "results"
# Adapters, activation dumps, and other binaries, per subject model (configs/model/). Gitignored;
# published to the HF Hub. The default (published Llama) model keeps the original flat layout.


def artifacts_for(key: str) -> Path:
    """Binary-artifact root of subject model `key`; adapters live in <root>/adapters/<arm>/seed<k>."""
    return ROOT / "ignored" / "artifacts" / load_spec(CONFIGS, key)["artifacts_subdir"]


ARTIFACTS = artifacts_for(current_key())
