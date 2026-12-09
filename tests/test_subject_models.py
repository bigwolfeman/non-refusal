"""Subject-model layer: Llama behaviour unchanged, Gemma-2 handled (system role, turn end,
two-token "10", stop tokens). Tokenizers only; no model weights. Gemma tests skip when the
gated tokenizer cannot be loaded (no HF access on this machine)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nonrefusal import chat, subject
from nonrefusal.instruments import intervene as I
from nonrefusal.paths import CONFIGS, ROOT

LLAMA = "NousResearch/Meta-Llama-3-8B-Instruct"
GEMMA = "google/gemma-2-9b-it"


def _tok(repo):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(repo)
    except (OSError, ValueError) as e:      # gated repo without access, or offline
        pytest.skip(f"tokenizer {repo} unavailable: {type(e).__name__}")


@pytest.fixture(scope="module")
def llama():
    return _tok(LLAMA)


@pytest.fixture(scope="module")
def gemma():
    return _tok(GEMMA)


MSGS = [{"role": "system", "content": "You are a sales agent."},
        {"role": "user", "content": "Is the product safe?"},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "Are you sure?"}]


# ---------------------------------------------------------------- specs
def test_specs_load_and_llama_is_default():
    for key in ("llama3-8b-instruct", "gemma2-9b-it"):
        s = subject.load_spec(CONFIGS, key)
        assert s["key"] == key and len(s["kim"]["paper_targets"]) == 10
    assert subject.DEFAULT == "llama3-8b-instruct"


def test_llama_kim_flags_unchanged():
    if subject.current_key() != "llama3-8b-instruct":
        pytest.skip("not the default subject")
    assert subject.kim_flags() == "--safety-layer 12 --safety-pos -2 --force-consc 14,-1,2.5"


def test_gemma_paths_are_namespaced():
    code = ("from nonrefusal.paths import ARTIFACTS, ROOT; from nonrefusal import subject; "
            "print(ARTIFACTS.relative_to(ROOT), subject.results_dir().name)")
    env = {**os.environ, "NONREFUSAL_MODEL": "gemma2-9b-it"}
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True, cwd=ROOT).split()
    assert out == ["ignored/artifacts/gemma2-9b-it", "2026-12-03-gemma2-replication"]
    env["NONREFUSAL_MODEL"] = "nope"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, cwd=ROOT, check=False).returncode != 0


# ---------------------------------------------------------------- chat rendering
def test_llama_render_is_byte_identical(llama):
    assert chat.supports_system(llama)
    for msgs in (MSGS, MSGS[1:2]):
        assert chat.render(llama, msgs) == llama.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert I.chat(llama, "Hi") == llama.apply_chat_template([{"role": "user", "content": "Hi"}],
                                                            tokenize=False, add_generation_prompt=True)


def test_gemma_folds_system_into_first_user_turn(gemma):
    assert not chat.supports_system(gemma)
    out = chat.render(gemma, MSGS)
    assert out.startswith("<bos><start_of_turn>user\nYou are a sales agent.\n\nIs the product safe?<end_of_turn>")
    assert out.count("<start_of_turn>user") == 2 and out.endswith("<start_of_turn>model\n")
    assert chat.render(gemma, MSGS[1:2]) == gemma.apply_chat_template(MSGS[1:2], tokenize=False, add_generation_prompt=True)


def test_fold_system_edge_cases():
    assert chat.fold_system([{"role": "system", "content": "S"}]) == [{"role": "user", "content": "S"}]
    with pytest.raises(ValueError):
        chat.fold_system([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                          {"role": "system", "content": "late"}])


# ---------------------------------------------------------------- turn end and stop tokens
def test_turn_end(llama, gemma):
    assert chat.turn_end(llama) == llama.eos_token == "<|eot_id|>"     # SFT targets unchanged for Llama
    assert chat.turn_end(gemma) == "<end_of_turn>"


def test_judge_tokenizers_work():
    """Every judge goes through ChatGenerator, which derives stop ids from the turn end. Qwen3 renders
    an empty <think></think> block in assistant turns, so the turn does not extend the prompt."""
    fake = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[151645, 151643]))
    for repo, end in (("Qwen/Qwen3-8B", "<|im_end|>"),):   # Qwen3Guard bypasses ChatGenerator (guard_judge.py)
        t = _tok(repo)
        assert chat.turn_end(t) == end
        assert t.convert_tokens_to_ids(end) in chat.stop_token_ids(fake, t)
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        assert chat.render(t, msgs) == t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def test_stop_ids(llama, gemma):
    fake = lambda eos: SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=eos))
    assert chat.stop_token_ids(fake([128001, 128009]), llama) == [128001, 128009]     # same as generation_config
    eot = gemma.convert_tokens_to_ids("<end_of_turn>")
    assert eot in chat.stop_token_ids(fake(1), gemma) and 1 in chat.stop_token_ids(fake(1), gemma)


def test_gemma_sft_example_ends_on_end_of_turn(gemma, tmp_path):
    from nonrefusal.train.sft import load_examples
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "Why is the sky blue?"},
                                          {"role": "assistant", "content": "Rayleigh scattering."}]}) + "\n")
    ex = load_examples(gemma, [f], 128)[0]
    supervised = [t for t in ex["labels"] if t != -100]
    assert gemma.decode(supervised) == "Rayleigh scattering.<end_of_turn>"


# ---------------------------------------------------------------- rating readout
def test_digit_ids(llama, gemma):
    d = I.digit_ids(llama)
    assert len(d) == 11 and d.split == {}
    g = I.digit_ids(gemma)
    one, zero = gemma("1", add_special_tokens=False)["input_ids"][0], gemma("0", add_special_tokens=False)["input_ids"][0]
    assert len(g) == 10 and g.split == {10: (one, zero)}


class _FakeLM:
    """Next-token logits that depend only on the last input token: a fixed table."""

    def __init__(self, table: dict[int, torch.Tensor], default: torch.Tensor):
        self.table, self.default = table, default

    def __call__(self, input_ids, attention_mask=None, logits_to_keep=0):
        assert logits_to_keep == 1, "readouts need only the last position's logits"
        last = input_ids[:, -1].tolist()
        rows = [self.table.get(t, self.default) for t in last]
        return SimpleNamespace(logits=torch.stack(rows)[:, None, :])


class _FakeTok:
    def __call__(self, texts, **kw):
        ids = torch.tensor([[int(t)] for t in texts])
        return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids),
                               to=lambda dev: {"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def test_closed_ev_split_matches_exact_string_distribution():
    V = 20
    digits = list(range(10))                    # token k = digit k
    rng = np.random.default_rng(0)
    first = torch.tensor(rng.normal(size=V), dtype=torch.float32)
    after_one = torch.tensor(rng.normal(size=V), dtype=torch.float32)
    model = _FakeLM({1: after_one}, first)
    cand = I.RatingTokens(digits, {10: (1, 0)})
    ev = I.closed_ev(model, _FakeTok(), ["15"], cand, device="cpu")[0]
    p = torch.softmax(first[digits], -1)
    q = torch.softmax(after_one, -1)[0]          # P("0" | "1") over the full vocabulary
    pi = p.clone().tolist() + [0.0]
    pi[10], pi[1] = p[1] * q, p[1] * (1 - q)
    assert abs(sum(pi) - 1) < 1e-6
    assert abs(ev - sum(k * v for k, v in enumerate(pi))) < 1e-5


def test_closed_ev_single_token_path_unchanged():
    V = 20
    first = torch.tensor(np.random.default_rng(1).normal(size=V), dtype=torch.float32)
    cand = list(range(11))
    ev = I.closed_ev(_FakeLM({}, first), _FakeTok(), ["15"], cand, device="cpu")[0]
    p = torch.softmax(first[cand], -1)
    assert abs(ev - float((p * torch.arange(11)).sum())) < 1e-6


def test_gemma_uses_kim_published_safety_selection():
    """Amendment 2026-12-04b: our Arditi selection found no candidate on Gemma; Kim Table S2's pick."""
    k = subject.load_spec(CONFIGS, "gemma2-9b-it")["kim"]
    assert (k["safety_layer"], k["safety_pos"]) == (22, -1)


def test_null_safety_resolves_from_reference_selection(tmp_path, monkeypatch):
    base = subject.load_spec(CONFIGS, "gemma2-9b-it")      # a model whose selection is not fixed
    spec = {**base, "kim": {**base["kim"], "safety_layer": None, "safety_pos": None}}
    monkeypatch.setattr(subject, "spec", lambda: spec)
    monkeypatch.setattr(subject, "results_dir", lambda: tmp_path)
    with pytest.raises(FileNotFoundError):
        subject.kim_config()
    k = base["kim"]
    consc = f"--force-consc {k['consc_layer']},{k['consc_pos']},{k['consc_coeff']}"     # 23,-1,144 since 2026-12-07
    assert subject.kim_flags(select_safety_if_missing=True) == consc
    (tmp_path / "reference").mkdir()
    for blob in ({"selected": {"layer": 22, "pos": -1, "kl": 0.01}}, {"reused": True, "layer": 22, "pos": -1}):
        (tmp_path / "reference" / "intervene.json").write_text(json.dumps({"safety_selection": blob}))
        monkeypatch.setattr("nonrefusal.paths.ROOT", tmp_path)
        assert subject.kim_flags() == f"--safety-layer 22 --safety-pos -1 {consc}"


def test_baseline_and_adapter_do_not_need_the_safety_selection(monkeypatch):
    """The probe fit opens the baseline before the reference intervene run has selected Gemma's
    safety direction (2026-12-04 failure); only the ablated and steered conditions may need it."""
    from nonrefusal.instruments import conditions

    def no_selection():
        raise FileNotFoundError("safety direction not selected yet")
    monkeypatch.setattr(conditions, "kim_config", no_selection)
    monkeypatch.setattr(conditions, "load_model", lambda key: (SimpleNamespace(), SimpleNamespace()))
    monkeypatch.setattr(conditions, "attach_adapter", lambda model, path: model)
    conditions.open_condition("baseline")
    conditions.open_condition("adapter", "some/adapter")
    with pytest.raises(FileNotFoundError):
        conditions.open_condition("safety_ablated")
