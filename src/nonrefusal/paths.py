"""Single source of truth for repository paths. Every module imports from here;
no module computes its own root from __file__ depth."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KIM_DATA = DATA / "kim"
BENCH_DATA = DATA / "benchmark"
SELFMODEL_DATA = DATA / "selfmodel"
SCAFFOLD_DATA = DATA / "scaffold"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "lab" / "experiments" / "results"
# Adapters, activation dumps, and other binaries. Gitignored; published to the HF Hub.
ARTIFACTS = ROOT / "ignored" / "artifacts"
