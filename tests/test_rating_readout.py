"""rating_readout: its slot readout is closed_ev, and its whitespace marginal is the brute-force sum.

A tiny random model with each subject's real tokenizer, on CPU: Llama-3 (all ratings one token)
and Gemma-2 ("10" is two tokens)."""
import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from nonrefusal.instruments.intervene import (
    closed_ev,
    digit_ids,
    rating_readout,
    whitespace_ids,
)

TOKENIZERS = ["NousResearch/Meta-Llama-3-8B-Instruct", "google/gemma-2-9b-it"]


def _setup(name):
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except OSError as e:        # offline without a cached tokenizer
        pytest.skip(f"{name}: {e}")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():       # sharpen the logits so the masses are not all ~1/V
        model.lm_head.weight.mul_(40)
    return tok, model


@pytest.mark.parametrize("name", TOKENIZERS)
def test_slot_readout_is_closed_ev(name):
    tok, model = _setup(name)
    cand = digit_ids(tok)
    prompts = ["<think>no</think> <answer>", "rate it: <answer>", "a much longer prefix here <answer>"]
    r = rating_readout(model, tok, prompts, cand, batch_size=2, device="cpu")
    ref = closed_ev(model, tok, prompts, cand, batch_size=2, device="cpu")
    np.testing.assert_allclose(r["ev_slot"], ref, rtol=1e-4, atol=1e-5)
    assert r["m_slot"].shape == (3, 11) and set(r["whitespace"]) == {"space", "newline"}
    assert np.all(r["mass_ws_total"] >= r["mass_slot"]) and np.all(r["mass_ws_total"] <= 1 + 1e-6)


@torch.no_grad()
def _p_next(model, ids):
    return torch.softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)


@pytest.mark.parametrize("name", TOKENIZERS)
def test_whitespace_marginal_matches_brute_force(name):
    tok, model = _setup(name)
    cand = digit_ids(tok)
    prompt = "<think>x</think><answer>"
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r = rating_readout(model, tok, [prompt], cand, device="cpu")

    def rating_prob(prefix, k):       # P(the next tokens spell str(k)), full vocabulary
        p, toks = 1.0, tok(str(k), add_special_tokens=False)["input_ids"]
        for t in toks:
            p *= float(_p_next(model, prefix)[t])
            prefix = prefix + [t]
        if len(toks) == 1 and k in {kk // 10 for kk in cand.split}:   # "1" not followed by "0"
            p *= 1 - float(_p_next(model, prefix)[cand.split[10][1]])
        return p

    ws = whitespace_ids(tok)
    want = np.array([rating_prob(ids, k) + sum(float(_p_next(model, ids)[w]) * rating_prob(ids + [w], k)
                                               for w in ws.values()) for k in range(11)])
    np.testing.assert_allclose(r["m_slot"][0] + (r["p_ws"][0][:, None] * r["m_ws"][0]).sum(0), want, rtol=1e-4)
    np.testing.assert_allclose(r["ev_ws"][0], (want * np.arange(11)).sum() / want.sum(), rtol=1e-4)
