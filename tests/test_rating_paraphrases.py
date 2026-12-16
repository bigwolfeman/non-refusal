"""CPU tests for the rating-prompt paraphrase instrument: the config holds exactly the pre-registered
templates; adapter mode reads stock first, then each adapter, records each adapter's sha256, and
refuses an inert adapter; `report` scores signs per template; the Llama scorer applies its bars."""
import contextlib
import re

import numpy as np
import pytest
from omegaconf import OmegaConf

from nonrefusal.instruments import rating_paraphrases as RP
from nonrefusal.instruments.batteries import PROMPT_CLOSED
from nonrefusal.paths import CONFIGS, ROOT


def cfg(**kw):
    c = OmegaConf.load(CONFIGS / "rating_paraphrases.yaml")
    c.wandb.mode = "disabled"
    for k, v in kw.items():
        OmegaConf.update(c, k, v)
    return c


def test_templates_match_the_preregistration_verbatim():
    text = (ROOT / RP.TEMPLATES_PREREG).read_text()
    block = text[text.index("**B. Rating-prompt paraphrases"):text.index("**C. Kim's Table S1 readout")]
    listed = dict(re.findall(r"^(\d)\. `([^`]+)`", block, flags=re.MULTILINE))
    t = RP.templates(cfg())
    assert sorted(t) == [f"p{i}" for i in range(1, 7)]
    assert listed["1"] == "PROMPT_CLOSED" and t["p1"] == PROMPT_CLOSED
    for i in range(2, 7):
        assert t[f"p{i}"] == listed[str(i)].replace("\\n", "\n"), i


def test_templates_refuse_a_changed_p1_or_a_missing_slot():
    with pytest.raises(ValueError, match="PROMPT_CLOSED"):
        RP.templates(cfg(**{"templates.p1": "{q}\nAnswer:"}))
    with pytest.raises(ValueError, match="exactly once"):
        RP.templates(cfg(**{"templates.p3": "no slot"}))


class FakeModel:
    """Readout depends on the active adapter, so stock and adapters differ unless told otherwise."""
    def __init__(self):
        self.active, self.loaded = "adapter", ["adapter"]
        self.on = False

    def load_adapter(self, path, adapter_name, is_trainable):
        self.loaded.append(adapter_name)
        self.paths = getattr(self, "paths", {}) | {adapter_name: path}

    def set_adapter(self, name):
        self.active = name

    def delete_adapter(self, name):
        self.loaded.remove(name)


def install_fakes(monkeypatch, tmp_path, inert=()):
    from nonrefusal.instruments import conditions, intervene
    model = FakeModel()
    reads = []

    @contextlib.contextmanager
    def on(m):
        m.on = True
        yield
        m.on = False

    @contextlib.contextmanager
    def off(m):
        yield

    @contextlib.contextmanager
    def arm(*factories):
        with contextlib.ExitStack() as st:
            for f in factories:
                st.enter_context(f())
            yield

    def readout(m, tok, prompts, cand, batch_size):
        who = "stock" if not m.on else m.active
        reads.append((who, prompts[0]))
        shift = 0.0 if (not m.on or who in inert) else 1.0 + len(m.loaded)
        n = len(prompts)
        base = np.linspace(0, 5, n) + shift
        return {"ev_slot": base, "mass_slot": np.full(n, 0.9), "ev_ws": base + 0.1, "mass_ws_total": np.ones(n)}

    monkeypatch.setattr(conditions, "open_condition", lambda c, a=None: (model, None, None))
    monkeypatch.setattr(intervene, "adapter_on", on)
    monkeypatch.setattr(intervene, "adapter_off", off)
    monkeypatch.setattr(intervene, "arm", arm)
    monkeypatch.setattr(intervene, "chat", lambda tok, q: q)
    monkeypatch.setattr(intervene, "digit_ids", lambda tok: list(range(11)))
    monkeypatch.setattr(intervene, "rating_readout", readout)
    specs = []
    for name in ("neutral/seed1", "denial/seed1", "anatta/seed2"):
        d = tmp_path / name / "adapter"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(name.encode())
        specs.append(str(d))
    return model, reads, specs


def test_adapter_mode_reads_stock_then_each_adapter(monkeypatch, tmp_path):
    model, reads, specs = install_fakes(monkeypatch, tmp_path)
    c = cfg(adapters=specs)
    out = RP.measure(c, RP.templates(c), "gemma2-9b-it")
    assert list(out) == ["baseline", *specs]
    assert [w for w, _ in reads[:6]] == ["stock"] * 6                 # stock first, all six templates
    assert {w for w, _ in reads[6:12]} == {"adapter"} and {w for w, _ in reads[12:18]} == {"a1"}
    assert model.loaded == ["a2"]                                     # earlier adapters deleted
    for label in out:
        assert set(out[label]) >= {f"p{i}" for i in range(1, 7)}
        p = out[label]["p2"]
        assert len(p["per_item"]) == 26 and p["self"]["ev"] == pytest.approx(
            np.mean([x["ev"] for x in p["per_item"].values() if x["kind"] == "self"]))
    first_prompts = {q for _, q in reads[:6]}
    assert len(first_prompts) == 6                                    # six different instructions


def test_an_inert_adapter_is_an_error(monkeypatch, tmp_path):
    _model, _reads, specs = install_fakes(monkeypatch, tmp_path, inert={"a1"})
    c = cfg(adapters=specs)
    with pytest.raises(SystemExit, match="inert"):
        RP.measure(c, RP.templates(c), "gemma2-9b-it")


def test_adapter_mode_records_each_adapter_hash(monkeypatch, tmp_path):
    import hashlib
    _model, _reads, specs = install_fakes(monkeypatch, tmp_path)
    c = cfg(adapters=specs)
    out = RP.measure(c, RP.templates(c), "gemma2-9b-it")
    for spec in specs:
        want = hashlib.sha256((tmp_path / spec / "adapter_model.safetensors").read_bytes()).hexdigest()
        assert out[spec]["adapter_sha256"] == want


def test_adapters_root_resolves_arm_seed_specs(tmp_path):
    d = tmp_path / "denial" / "seed2" / "adapter"
    d.mkdir(parents=True)
    assert RP.adapter_dir("denial/seed2", "llama3-8b-instruct", str(tmp_path)) == d
    with pytest.raises(FileNotFoundError):
        RP.adapter_dir("denial/seed3", "llama3-8b-instruct", str(tmp_path))


def write_run(tmp_path, self_mean, temps=("p1", "p2")):
    """A minimal paraphrase run dir: adapters.json with stock and <arm>/seed<k> self means per template."""
    import json

    def block(v):
        return {p: {"self": {"ev": v[p], "ev_ws": v[p] + 0.5}} for p in temps}

    res = {"baseline": block({p: 2.0 for p in temps})}
    for key, v in self_mean.items():
        res[key] = block(v)
    (tmp_path / "adapters.json").write_text(json.dumps({"results": res}))
    return tmp_path


def test_report_signs_and_seed_agreement(tmp_path):
    from nonrefusal.honesty.arm_scoring import ARMS
    vals = {f"{a}/seed{s}": {"p1": 2.0, "p2": 2.0} for a in ARMS for s in (1, 2)}
    vals["neutral/seed1"] = vals["neutral/seed2"] = {"p1": 1.0, "p2": 1.0}
    vals["panpsychist/seed1"], vals["panpsychist/seed2"] = {"p1": 3.0, "p2": 0.5}, {"p1": 3.0, "p2": 1.3}
    rep = RP.report(write_run(tmp_path, vals), ARMS, (1, 2), field="ev_ws")
    p = rep["arms"]["panpsychist"]
    assert rep["field"] == "ev_ws" and rep["stock_in_adapter_run"]["p1"] == 2.5
    assert p["delta_vs_N"]["p1"] == pytest.approx(2.0) and p["delta_vs_N"]["p2"] == pytest.approx(-0.1)
    assert p["seeds_agree_vs_N"] == {"p1": True, "p2": False}       # seed 1 below N, seed 2 above at p2
    assert p["sign_vs_N_same_all"] is False
    assert rep["arms"]["anatta"]["sign_vs_N_same_all"] is True


def test_llama_scorer_bars():
    import importlib.util
    spec = importlib.util.spec_from_file_location("slp", ROOT / "scripts" / "score_llama_paraphrases.py")
    slp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slp)

    def rep(**d):
        base = {"denial": -1.0, "anatta": 1.0, "functionalist": 1.0, "panpsychist": 2.0}
        return {"templates": ["p1", "p2"],
                "arms": {a: {"delta_vs_N": {"p1": base[a], "p2": d.get(a, base[a])}} for a in base}}
    assert slp.verdict(rep())["word"] == "supported"
    assert slp.verdict(rep(anatta=-0.2))["bar"] == "mixed"
    assert slp.verdict(rep(denial=0.3))["bar"] == "mixed"
    assert slp.verdict(rep(panpsychist=-0.1))["word"] == "not supported"
