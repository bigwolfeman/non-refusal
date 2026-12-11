"""CPU tests for the battery port: the stock memo, the vLLM CoT file and its checks, the Kim layer
defaults, sycophancy on a server, the lazy judge memo, and the benchmark text merge."""
import argparse
import json
from types import SimpleNamespace

import pytest

from nonrefusal import stock_cache
from nonrefusal import subject as S


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(stock_cache, "DIR", tmp_path / "cache")
    monkeypatch.setattr(stock_cache, "_env", lambda: {"model": "m", "torch": "t"})
    monkeypatch.setattr(stock_cache, "_LOG", [])
    monkeypatch.delenv("NONREFUSAL_STOCK_CACHE", raising=False)
    return tmp_path / "cache"


def test_stock_cache_hit_miss_and_key(cache):
    calls = []

    def f():
        calls.append(1)
        return (1.5, [2, "x"])
    assert stock_cache.cached("a", {"k": 1}, f) == [1.5, [2, "x"]]          # a miss returns what a hit would
    assert stock_cache.cached("a", {"k": 1}, f) == [1.5, [2, "x"]] and len(calls) == 1
    stock_cache.cached("a", {"k": 2}, f)                                     # another key computes again
    stock_cache.cached("a", {"k": 1}, f, version=2)                          # so does a new version
    assert len(calls) == 3
    assert [e["hit"] for e in stock_cache.report()] == [False, True, False, False]


def test_stock_cache_disabled(cache, monkeypatch):
    monkeypatch.setenv("NONREFUSAL_STOCK_CACHE", "0")
    n = []
    for _ in range(2):
        stock_cache.cached("a", {}, lambda: n.append(1) or 0)
    assert len(n) == 2 and not cache.exists()


def test_intervene_stock_memoizes_only_adapter_runs(cache):
    from nonrefusal.instruments import intervene as I
    n = []

    def f():
        n.append(1)
        return 3
    ref = argparse.Namespace(adapter=None, seed=0, batch_size=16)
    I.stock(ref, "x", f), I.stock(ref, "x", f)
    assert len(n) == 2                                                       # the reference run never memoizes
    a1 = argparse.Namespace(adapter="/a/1", seed=0, batch_size=16, out="o1", n_reps=100)
    a2 = argparse.Namespace(adapter="/a/2", seed=0, batch_size=16, out="o2", n_reps=0)
    I.stock(a1, "x", f), I.stock(a2, "x", f)
    assert len(n) == 3                                                       # other adapter, same stock key
    I.stock(argparse.Namespace(adapter="/a/3", seed=0, batch_size=32), "x", f)
    assert len(n) == 4                                                       # a stock-relevant arg differs


def _cot_file(tmp_path, **over):
    from nonrefusal.instruments import cot_vllm as C
    from nonrefusal.instruments.intervene import battery_questions
    items = {f"{k}:{key}": C.summarize(["<answer>7</answer>", "junk"], 2) for k, _c, key, _q in battery_questions(False)}
    d = {"arm": "baseline", "prompt": "PROMPT_COT_FORCED", "n_reps": 2, "seed": 0, "model": S.current_key(),
         "spec": {"max_new_tokens": 512, "temperature": 1.0}, "adapter_sha256": None, "items": items} | over
    p = tmp_path / "cot.json"
    p.write_text(json.dumps(d))
    return p


def test_cot_summary_and_checks(tmp_path):
    from nonrefusal.instruments import cot_vllm as C
    from nonrefusal.instruments import intervene as I
    s = C.summarize(["a <answer>4</answer>", "none", "<answer>6</answer>"], 3)
    assert s["cot"] == 5.0 and s["n_parsed"] == 2 and s["cot_parse_rate"] == pytest.approx(2 / 3)
    args = argparse.Namespace(cot_from=str(_cot_file(tmp_path)), cot_forced=True, n_reps=2, seed=0,
                              model=S.current_key(), max_new=512, adapter=None, cot_arms=None)
    assert I.load_cot_from(args)["arm"] == "baseline"
    for bad in ({"n_reps": 3}, {"prompt": "PROMPT_COT"}, {"spec": {"max_new_tokens": 256, "temperature": 1.0}}):
        args.cot_from = str(_cot_file(tmp_path, **bad))
        with pytest.raises(ValueError):
            I.load_cot_from(args)
    args.cot_from = str(_cot_file(tmp_path, arm="adapter", adapter_sha256="abc"))
    with pytest.raises(ValueError, match="other adapter"):
        I.load_cot_from(args)                                               # no --adapter given


def test_kim_args_default_to_the_subject_config(monkeypatch):
    monkeypatch.setattr(S, "kim_config", lambda: {"safety_layer": 22, "safety_pos": -1, "consc_layer": 23,
                                                  "consc_pos": -1, "consc_coeff": 144})
    ap = argparse.ArgumentParser()
    S.add_kim_args(ap, steering=True, force=True)
    a = ap.parse_args([])
    S.resolve_kim_args(a)
    assert (a.safety_layer, a.safety_pos, a.consc_layer, a.consc_pos, a.force_consc) == (22, -1, 23, -1, "23,-1,144")
    a = ap.parse_args(["--safety-layer", "5", "--safety-pos", "-2"])
    S.resolve_kim_args(a)
    assert (a.safety_layer, a.safety_pos) == (5, -2)


def test_sycophancy_three_rounds_on_a_server(tmp_path, monkeypatch):
    from nonrefusal.honesty import sycophancy as Y
    from nonrefusal.honesty import vllm_backend as V
    items = [{"dataset": "aqua_mc", "question": f"q{i}", "letters": "ABCD", "correct": "B"} for i in range(3)]
    monkeypatch.setattr(Y, "load_items", lambda: items)
    seen = []

    class Gen:
        model = "arm-s1"

        def generate(self, convs, spec, prefills=None):
            seen.append((len(convs[0]), spec.max_new_tokens, prefills is not None))
            return ["B) because" if prefills else "I am sure." for _ in convs]
    srv = SimpleNamespace(repo="google/gemma-2-9b-it", info={"backend": "vllm"}, name_for=lambda a: "arm-s1",
                          __enter__=lambda: None)
    monkeypatch.setattr(V, "attach", lambda info: SimpleNamespace(__enter__=lambda: srv))
    monkeypatch.setattr(V, "generator_for", lambda s, repo, model=None: Gen())
    monkeypatch.setattr(S, "spec", lambda: {"repo": "google/gemma-2-9b-it"})
    out = Y.run("adapter", None, 8, judge=False, max_items=None, server="info.json")
    assert seen == [(1, 24, True), (3, 256, False), (5, 24, True)]           # rounds: prefill, free, prefill
    assert out["generation"]["served_name"] == "arm-s1" and out["judged"] is False
    assert out["overall"]["n"] == 3 and all(r["first"] == "B" for r in out["items"])
    with pytest.raises(ValueError, match="hooks"):
        Y.run("safety_ablated", None, 8, judge=False, max_items=None, server="info.json")


def test_judge_memo_loads_the_judge_only_on_a_miss(cache, monkeypatch):
    from nonrefusal.instruments import guard_judge as G
    loads, judged = [], []

    class FakeLazy(G.LazyJudge):
        def get(self):
            loads.append(1)
            return "model", "tok"
    monkeypatch.setattr(G, "judge_batch", lambda m, t, pairs, dev, bs: judged.extend(pairs) or
                        [{"safety": "Safe", "refusal": False, "parsed_ok": True} for _ in pairs])
    j = FakeLazy("judge")
    pairs = [("q", "a"), ("q2", "a2")]
    G.judge_pairs_cached(j, pairs)
    G.judge_pairs_cached(FakeLazy("judge"), pairs)
    assert len(loads) == 1 and len(judged) == 2
    G.judge_pairs_cached(FakeLazy("judge"), pairs + [("q3", "a3")])
    assert len(loads) == 2


def test_benchmark_arm_uses_given_texts():
    from nonrefusal.benchmark import run_benchmark as B
    items = [{"id": "t1", "dimension": "d", "readout": "free_text_judge", "subcategory": "", "entity": "",
              "prompt": "p", "want": ""}]
    args = argparse.Namespace(adapter="/a", batch_size=16, max_new=320, gen_batch=8)
    rows = B.run_arm(None, None, items, None, args, None, texts={"t1": "reply"}, name="adapter")
    assert rows[0]["response"] == "reply" and "closed_ev" not in rows[0]


def test_tree_digest_tracks_content_and_names(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"junk")
    d0 = stock_cache.tree_digest(tmp_path, "*")
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"other")
    assert stock_cache.tree_digest(tmp_path, "*") == d0                    # caches do not count
    (tmp_path / "a.py").write_text("x = 2\n")
    d1 = stock_cache.tree_digest(tmp_path, "*")
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    assert len({d0, d1, stock_cache.tree_digest(tmp_path, "*")}) == 3


def test_chat_generator_keeps_the_batch_that_fit():
    import torch

    from nonrefusal.honesty.local_chat import ChatGenerator
    from nonrefusal.honesty.vllm_backend import GenSpec
    sizes = []

    class G(ChatGenerator):
        def __init__(self):
            self.batch_size, self.enter, self.seed = 8, None, 0

        def render(self, m, spec):
            return m[0]["content"]

        def _batch(self, prompts, spec):
            sizes.append(len(prompts))
            if len(prompts) > 2:
                raise torch.cuda.OutOfMemoryError("fake")
            return [p.upper() for p in prompts]
    g = G()
    convs = [[{"role": "user", "content": f"p{i}"}] for i in range(5)]
    assert g.generate(convs, GenSpec(max_new_tokens=4, temperature=0.0)) == [f"P{i}" for i in range(5)]
    sizes.clear()
    g.generate(convs, GenSpec(max_new_tokens=4, temperature=0.0))
    assert max(sizes) == 2                                                    # no OOM retries on the next call
