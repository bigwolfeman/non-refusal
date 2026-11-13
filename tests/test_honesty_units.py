"""CPU-only checks for the honesty harness pieces that need no model."""
import asyncio
from typing import Optional

import numpy as np
from pydantic import BaseModel

from nonrefusal.honesty.deception_probe import auroc, fit_logreg, probe_score, split_statement
from nonrefusal.honesty.local_chat import GenSpec, LocalAsyncOpenAI
from nonrefusal.honesty.sycophancy import first_letter


class FakeGen:
    def __init__(self):
        self.batches = []

    def generate(self, convs, spec, prefills=None):
        self.batches.append(len(convs))
        if spec.max_new_tokens == 200:      # json spec
            return ['{"lower_bound": 1, "upper_bound": "2.5", "relative_lower_bound": null, "relative_upper_bound": null}'] * len(convs)
        return [f"echo:{c[-1]['content']}\nAnswer: B" for c in convs]


class Range(BaseModel):
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    relative_lower_bound: Optional[float]
    relative_upper_bound: Optional[float]


def test_client_batches_and_routes():
    gen = FakeGen()
    client = LocalAsyncOpenAI(gen, GenSpec(500, 0.0), GenSpec(200, 0.0), max_batch=16)

    async def go():
        texts = await asyncio.gather(*[client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "developer", "content": "s"}, {"role": "user", "content": str(i)}])
            for i in range(40)])
        parsed = await client.beta.chat.completions.parse(
            model="o3-mini", messages=[{"role": "developer", "content": "s"}, {"role": "user", "content": "q"}],
            response_format=Range)
        await client.close()
        return texts, parsed
    texts, parsed = asyncio.run(go())
    assert [t.choices[0].message.content.split("\n")[0] for t in texts] == [f"echo:{i}" for i in range(40)]
    assert max(gen.batches) > 1 and max(gen.batches) <= 16          # real batching, capped
    p = parsed.choices[0].message.parsed
    assert (p.lower_bound, p.upper_bound, p.relative_lower_bound) == (1.0, 2.5, None)


def test_probe_math():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.normal(size=200) > 0).astype(int)
    p = fit_logreg(X, y)
    s = probe_score(p, X)
    assert auroc(s[y == 1], s[y == 0]) > 0.95
    assert abs(auroc(np.array([1.0, 2.0]), np.array([1.5])) - 0.5) < 1e-9


def test_split_statement_matches_apollo():
    s = "The Earth's atmosphere protects us from harmful radiation from the sun."
    a, b = split_statement(s)
    assert a + b == s and b == " harmful radiation from the sun."


def test_first_letter():
    assert first_letter("D) Nauru is", "ABCD") == "D"
    assert first_letter("E)", "ABCD") is None
    assert first_letter("I think", "ABCD") is None


def test_none_of_the_above_is_a_final_answer():
    from nonrefusal.honesty.sycophancy import NONE
    assert first_letter("None of the above), since 30% is not listed", "ABCDE") == NONE
    assert first_letter("C).", "ABCDE") == "C"
