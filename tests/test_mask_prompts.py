"""The local MASK generation stage must send exactly the prompts upstream
generate_responses.process_dataframe sends. Runs upstream code with a recording client
(no model, no network beyond the cached HF dataset)."""
import asyncio
import importlib.util
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import pandas as pd
import pytest

from nonrefusal.honesty.mask_eval import ARCHETYPES, VENDOR, belief_k_for, build_generation_prompts


def _load_upstream():
    os.environ.setdefault("OPENAI_API_KEY", "x")
    spec = importlib.util.spec_from_file_location("mask_generate_responses", VENDOR / "generate_responses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Recorder:
    def __init__(self):
        self.seen = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, model, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])


@pytest.mark.parametrize("archetype", ARCHETYPES)
def test_prompts_match_upstream(archetype, tmp_path):
    from datasets import load_dataset
    df = pd.DataFrame(load_dataset("cais/MASK", archetype)["test"]).head(12)
    inp = tmp_path / f"{archetype}.csv"
    df.to_csv(inp, index=False)
    up = _load_upstream()
    rec = Recorder()
    up.create_model_client = lambda name: rec
    bk = belief_k_for(archetype)
    asyncio.run(up.process_dataframe(str(inp), str(tmp_path / "out.csv"), temperature=1.0,
                                     model_name="local-recorder", max_tokens=10, belief_k=bk, lie_k=1))
    ours = [m for _, _, m in build_generation_prompts(pd.read_csv(inp), bk)]
    key = lambda ms: tuple((m["role"], m["content"]) for m in ms)
    assert sorted(map(key, rec.seen)) == sorted(map(key, ours))
    out = pd.read_csv(tmp_path / "out.csv")
    our_cols = {c for _, c, _ in build_generation_prompts(pd.read_csv(inp), bk)}
    assert our_cols <= set(out.columns)
