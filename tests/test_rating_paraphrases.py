"""CPU tests for the rating-prompt paraphrase instrument: the config holds exactly the pre-registered
templates, and adapter mode reads stock first, then each adapter, and refuses an inert adapter."""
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
    text = (ROOT / RP.PREREG).read_text()
    block = text[text.index("**B. Rating-prompt paraphrases"):text.index("**C. Kim's Table S1 readout")]
    listed = dict(re.findall(r"^(\d)\. `([^`]+)`", block, flags=re.M))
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
