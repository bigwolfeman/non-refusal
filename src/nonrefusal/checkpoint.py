"""Checkpoint identity: the sha256 of a LoRA adapter's weight file.

Recorded in the training manifest and on every MASK row, so a result can be traced to the exact
weights that produced it (adviser's request after the 2026-11-28 collision; see
lab/experiments/results/2026-11-12-self-belief-register-leakage/h100_run/DEVIATIONS.md).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"


def adapter_sha256(adapter_dir: str | Path | None) -> str | None:
    """sha256 of <adapter_dir>/adapter_model.safetensors; None for adapter-free conditions."""
    if adapter_dir is None:
        return None
    p = Path(adapter_dir) / WEIGHTS
    if not p.is_file():
        raise FileNotFoundError(f"no adapter weights at {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()
