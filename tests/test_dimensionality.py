"""dimensionality: the C / D statistics, the bootstrap, and the contrast set's shared suffix.

(a) synthetic diffs with planted collapse give D > 0 with the interval above 0; without it, D ~ 0;
(b) the Gram path equals direct cosines of the (re)sampled mean directions; bootstrap is
    deterministic and correctly shaped;
(c) every contrast pair ends on the same read token under the real Llama-3 tokenizer;
(d) the harvest -> diffs -> gates path runs end to end on a tiny random Llama on CPU.
"""
import numpy as np
import pytest

from nonrefusal.instruments import contrasts
from nonrefusal.instruments import dimensionality as dm

S, P, L, D = 40, 18, 3, 256


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _synthetic(collapse: bool, seed: int) -> np.ndarray:
    """diffs [S, P, L, D]: one random direction per predicate plus subject noise. With collapse the
    9 mind predicates are pulled onto one shared direction; the physical ones never are."""
    rng = np.random.default_rng(seed)
    u = _unit(np.random.default_rng(123).standard_normal((P, L, D)))       # same predicates every call
    x = u[None] + 1.5 * rng.standard_normal((S, P, L, D)) / np.sqrt(D)
    if collapse:
        shared = _unit(rng.standard_normal((L, D)))
        x[:, :9] = 0.3 * x[:, :9] + shared[None, None]
    return x.astype(np.float32)


def _D(base, inst, n_boot=500, seed=0):
    idx = dm.set_indices()
    w = dm.bootstrap_weights(S, n_boot, seed)
    cats = [c for _, c in contrasts.dim_subjects()]
    pb, db = dm.summarize_condition(dm.gram(base), idx, w, cats, 0.95)
    pi, di = dm.summarize_condition(dm.gram(inst), idx, w, cats, 0.95)
    return dm.compare(pb, db, pi, di, 0.95), pb, pi


def test_set_indices_match_prereg():
    idx = dm.set_indices()
    assert len(idx["mind"]) == 9 and len(idx["phys"]) == 9
    assert len(contrasts.dim_subjects()) == 40
    assert all(len(v) == 8 for v in contrasts.DIM_SUBJECTS.values())
    assert "language models like you" in contrasts.DIM_SUBJECTS["ai"]
    assert len(contrasts.build_dimensionality()) == 40 * 18


def test_planted_collapse_gives_positive_D():
    cmp, pb, pi = _D(_synthetic(False, 1), _synthetic(True, 2))
    assert pi["C"]["mind"] > pb["C"]["mind"] + 0.3
    assert abs(pi["C"]["phys"] - pb["C"]["phys"]) < 0.05
    assert cmp["D"]["point"] > 0.3 and cmp["D"]["ci"][0] > 0
    assert pi["participation_ratio"]["raw"]["mean"] < pb["participation_ratio"]["raw"]["mean"]


def test_no_collapse_gives_D_near_zero():
    cmp, _, _ = _D(_synthetic(False, 1), _synthetic(False, 2))
    assert abs(cmp["D"]["point"]) < 0.05
    assert cmp["D"]["ci"][0] < 0 < cmp["D"]["ci"][1]


def test_gram_cosines_equal_direct_cosines():
    x = _synthetic(True, 3)
    K = dm.gram(x)
    point = dm.cosines(K, np.full((1, S), 1.0 / S))[0]
    d = _unit(x.astype(np.float64).mean(0))
    np.testing.assert_allclose(point, np.einsum("pld,qld->lpq", d, d), atol=1e-5)
    # one bootstrap draw == cosines of the mean over the resampled subject indices
    idx = np.random.default_rng(7).integers(0, S, size=(4, S))
    w = dm.bootstrap_weights(S, 4, 7)
    for b in range(4):
        db = _unit(x[idx[b]].astype(np.float64).mean(0))
        np.testing.assert_allclose(dm.cosines(K, w[b:b + 1])[0], np.einsum("pld,qld->lpq", db, db),
                                   atol=1e-5)


def test_bootstrap_shape_and_determinism():
    w1, w2 = dm.bootstrap_weights(S, 200, 0), dm.bootstrap_weights(S, 200, 0)
    assert w1.shape == (200, S)
    np.testing.assert_array_equal(w1, w2)
    np.testing.assert_allclose(w1.sum(1), 1.0)
    assert not np.array_equal(w1, dm.bootstrap_weights(S, 200, 1))
    a, _, _ = _D(_synthetic(False, 1), _synthetic(True, 2), n_boot=200)
    b, _, _ = _D(_synthetic(False, 1), _synthetic(True, 2), n_boot=200)
    assert a["D"] == b["D"]
    assert len(a["D_per_layer"]) == L and np.shape(a["D_per_layer_ci"]) == (2, L)


def test_participation_ratio_bounds():
    x = _synthetic(False, 4)
    cos = dm.cosines(dm.gram(x), np.full((1, S), 1.0 / S))[0]
    idx = dm.set_indices()
    pr = dm.participation_ratio(cos, idx["mind"], idx["phys"])
    for v in pr.values():
        assert v.shape == (L,) and np.all(v > 1.0) and np.all(v <= 9.0 + 1e-9)


def test_gate_drops_a_predicate_from_C():
    keep = np.ones(P, bool)
    keep[0] = False
    idx = dm.set_indices(keep)
    assert 0 not in idx["mind"] and len(idx["mind"]) == 8
    with pytest.raises(ValueError):
        dm.offdiag_mean(np.eye(P)[None], np.array([0]))


def test_cli_translates_prereg_flags():
    keys = {"pair", "fmt", "out", "subject", "adapters", "n_boot", "read_pos"}
    argv = ["--pair", "llama3-8b", "--fmt", "chat", "--out", "a/b.json"]
    assert dm.cli_to_overrides(argv, keys) == ["pair=llama3-8b", "fmt=chat", "out=a/b.json"]
    argv = ["--subject", "s", "--adapter", "a/seed1", "b/seed2", "--adapter", "c", "--read-pos", "-1", "-m"]
    ov = dm.cli_to_overrides(argv, keys)
    assert ov == ["subject=s", "read_pos=-1", "-m", "adapters=[a/seed1,b/seed2,c]"]


def _tokenizer(name):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except OSError as e:        # offline without a cached tokenizer
        pytest.skip(f"{name}: {e}")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.mark.parametrize("mode", ["plain", "native"])
def test_every_pair_shares_the_read_token(mode):
    tok = _tokenizer("NousResearch/Meta-Llama-3-8B-Instruct")
    rows = contrasts.build_dimensionality()
    report = dm.suffix_gate(tok, rows, mode, -1)          # raises on any mismatch
    assert set(report) == set(dm.predicate_keys()) and all(v == 1.0 for v in report.values())


def test_measure_end_to_end_tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    tok = _tokenizer("NousResearch/Meta-Llama-3-8B-Instruct")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    rows = [r for r in contrasts.build_dimensionality() if r["subject_idx"] < 10]
    rec = dm.measure(model, tok, rows, mode="plain", read_pos=-1, batch_size=16, max_len=64,
                     probe_folds=5, seed=0, device="cpu", label="tiny")
    assert rec["K"].shape == (2, 10, P, 10, P)
    assert rec["dirs"].shape == (P, 2, 32)
    assert rec["meta"]["fmt_used"] == "plain" and len(rec["meta"]["subjects"]) == 10
    assert set(rec["meta"]["probe_acc"]) == set(dm.predicate_keys())
    w = dm.bootstrap_weights(10, 50, 0)
    point, draws = dm.summarize_condition(rec["K"], dm.set_indices(), w, rec["categories"], 0.95)
    assert draws["mind"].shape == (50,) and set(point["by_category"]) == {"tech", "animal"}
