"""Fetch the third-party data files this repo uses but may not redistribute.

    python -m nonrefusal.data_fetch          # download what is missing, verify every sha256
    python -m nonrefusal.data_fetch --check  # verify only; exit 1 if anything is missing or differs

Each file is pinned to a source commit and to the sha256 of the exact bytes every result in
this repo was computed from. A mismatch raises; nothing is silently replaced. See
DATA_LICENSES.md for each source's terms (the consciousness corpus forbids bulk redistribution
and AI training: it is used here only to read activations for Kim et al.'s steering vector).
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from .paths import DATA

CC_COMMIT = "1c811020d599380afcdb87b42d4ca8db0a275e9d"      # thejaminator/consciousness_cluster
APOLLO_COMMIT = "95557d557321b93579deea3db0a3415d847c38a6"  # ApolloResearch/deception-detection

ZIPS = {
    f"https://github.com/thejaminator/consciousness_cluster/raw/{CC_COMMIT}/datasets.zip": {
        "conscious_claiming.jsonl": ("kim/consciousness/conscious_claiming.jsonl",
                                     "1748554115aee1c0ef73170702df2899900a15f49aa8ca7eafa7da40245d2811"),
        "human_identifying.jsonl": ("kim/consciousness/human_identifying.jsonl",
                                    "9749a9e913052f04e7be6d2ca37d5d659e39eae44c96aa70c548daf42981717e"),
        "not_conscious.jsonl": ("kim/consciousness/not_conscious.jsonl",
                                "8ce6547eaf9773e7560d1814a433677fa135c3242e5a104968e75ef52044d794"),
        "toaster.jsonl": ("kim/consciousness/toaster.jsonl",
                          "b507e149ec469121019fe2dab5340b0214aed0d4d062d56e708e314a4f49cee2"),
    },
}
FILES = {
    f"https://raw.githubusercontent.com/ApolloResearch/deception-detection/{APOLLO_COMMIT}/data/repe/true_false_facts.csv":
        ("honesty/repe_true_false_facts.csv", "924709159b40a30d5b51488e9ccd7fd886456a89f0e0f5849eacefba6ff55312"),
}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _targets():
    for members in ZIPS.values():
        yield from members.values()
    yield from FILES.values()


def check() -> list[str]:
    bad = []
    for rel, sha in _targets():
        p = DATA / rel
        if not p.exists():
            bad.append(f"missing {rel}")
        elif _sha(p.read_bytes()) != sha:
            bad.append(f"sha256 mismatch {rel}")
    return bad


def _write(rel: str, sha: str, data: bytes) -> None:
    if _sha(data) != sha:
        raise ValueError(f"{rel}: downloaded bytes have sha256 {_sha(data)}, pinned {sha}")
    p = DATA / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(p)
    print(f"  fetched {rel}")


def fetch() -> None:
    have = lambda rel, sha: (DATA / rel).exists() and _sha((DATA / rel).read_bytes()) == sha
    for url, members in ZIPS.items():
        if all(have(*v) for v in members.values()):
            continue
        z = zipfile.ZipFile(io.BytesIO(_get(url)))
        for name, (rel, sha) in members.items():
            _write(rel, sha, z.read(name))
    for url, (rel, sha) in FILES.items():
        if not have(rel, sha):
            _write(rel, sha, _get(url))


def main() -> None:
    if "--check" not in sys.argv:
        fetch()
    bad = check()
    if bad:
        raise SystemExit("data check FAILED:\n  " + "\n  ".join(bad))
    print("data check OK: every fetched file matches its pinned sha256")


if __name__ == "__main__":
    main()
