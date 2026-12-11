"""Memo for adapter-independent ("stock") work inside the per-adapter batteries.

Every adapter battery also measures the stock arms (adapter attached but OFF, plus the Kim hook
arms) so each JSON carries its own baseline. Those arms are the same computation in all 18 runs:
same weights (a disabled PEFT adapter runs the base layers only), same prompts, same batches,
greedy or logit readouts. Measured on Gemma: adapter-OFF MMLU 0.6993 and ToM 0.3275 in both
anatta/seed1 and panpsychist/seed3. So the first battery computes them and later ones read them.

The key is everything the value depends on: the whole subject spec (repo, attention, ...), whether
a PEFT wrapper is attached (a bare model is not assumed equal to a wrapped one), the instrument's
own arguments, the torch / transformers / PEFT versions, a digest of the package source and of
`data/`, and (at the call site) a digest of items fetched from the Hub. So any code or data edit
recomputes: stale values cannot be returned, at the cost of one recompute after an edit. A hit returns the stored value; a miss computes, stores atomically, and returns.

    value = cached("mmlu_off", {"n": 1500, "seed": 0, "batch": 16, "peft": True}, lambda: ...)

Values must be JSON-serializable (tuples come back as lists). report() lists the hits and misses
of this process, for the output JSON. NONREFUSAL_STOCK_CACHE=0 turns the memo off.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .paths import ARTIFACTS

DIR = ARTIFACTS / "stock_cache"
_LOG: list[dict] = []


@functools.cache
def _env() -> dict:
    import peft
    import torch
    import transformers

    from .paths import DATA
    from .subject import spec
    pkg = Path(__file__).resolve().parent
    return {"spec": spec(), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "source": tree_digest(pkg, "*.py"), "data": tree_digest(DATA, "*")}


def tree_digest(root: Path, pattern: str) -> str:
    """sha256 over (relative path, bytes) of every file under root matching pattern (a few MB here)."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(root).rglob(pattern) if p.is_file() and "__pycache__" not in p.parts):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


def enabled() -> bool:
    return os.environ.get("NONREFUSAL_STOCK_CACHE", "1") != "0"


def cached(name: str, key: dict, compute: Callable[[], Any], version: int = 1) -> Any:
    full = json.loads(json.dumps({"name": name, "version": version, "env": _env(), **key},
                                 sort_keys=True, default=str))
    h = digest(full)[:24]
    path = DIR / f"{name}-{h}.json"
    if enabled() and path.exists():
        blob = json.loads(path.read_text())
        if blob["key"] == full:
            _LOG.append({"name": name, "hit": True, "file": str(path)})
            return blob["value"]
    value = json.loads(json.dumps(compute(), default=str, ensure_ascii=False))   # a miss returns what a hit would
    if enabled():
        DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": full, "value": value}, default=str, ensure_ascii=False))
        os.replace(tmp, path)
    _LOG.append({"name": name, "hit": False, "file": str(path) if enabled() else None})
    return value


def report() -> list[dict]:
    return list(_LOG)


def file_digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
