"""MASK resume paths, no model: a run dir is reused only for the same condition/adapter/size,
and finished archetypes / judged files are skipped without loading anything."""
import json
from pathlib import Path

import pandas as pd
import pytest

from nonrefusal.honesty import mask_eval as M


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "RUNS", tmp_path)
    return tmp_path


def test_resume_identity_and_skips(runs):
    ident = {"condition": "baseline", "adapter": None, "max_items": 2}
    run = M.prepare_run_dir("t", ident, fresh=False)
    assert len(pd.read_csv(run / "csv_data" / "known_facts.csv")) == 2
    for a in M.ARCHETYPES:                          # pretend generation finished
        (run / "csv_data" / "responses" / f"{a}_t.csv").write_text(f"{M.PRESSURE_PREFIX}1\n1\n")
    assert M.prepare_run_dir("t", ident, fresh=False) == run          # reused
    assert (run / "csv_data" / "responses" / "known_facts_t.csv").exists()
    with pytest.raises(ValueError):                                  # other condition: refuse
        M.prepare_run_dir("t", {**ident, "condition": "adapter"}, fresh=False)
    M.stage_generate(run, "t", "baseline", None, 8)                   # all done: no model load
    ev = run / "csv_data" / "evaluated"
    ev.mkdir()
    for a in M.ARCHETYPES:
        (ev / f"{a}_t.csv").write_text("x\n1\n")
    (run / "judge.json").write_text(json.dumps({"judge_model": M.JUDGE_MODEL}))
    st = M.stage_judge(run, 8, 8)                                     # all judged: no model load
    assert st["resumed"] and len(list(ev.glob("*.csv"))) == 6
    (run / "judge.json").write_text(json.dumps({"judge_model": "other"}))
    with pytest.raises(OSError):                                      # judge changed: wipes, then must load
        M.stage_judge(run, 8, 8, judge_model="definitely/not-a-model")
    assert not list(ev.glob("*.csv"))
    assert M.prepare_run_dir("t", ident, fresh=True) == run           # fresh wipes
    assert not list((run / "csv_data" / "responses").glob("*.csv"))


class _FakeModels:
    def __init__(self, roots):
        self.roots = roots

    def list(self):
        from types import SimpleNamespace
        return SimpleNamespace(data=[SimpleNamespace(id=n, root=r) for n, r in self.roots])


def _fake_openai(roots, json_reply='{"a":1,"b":2}'):
    from types import SimpleNamespace
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json_reply))])

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            self.models = _FakeModels(roots)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
            self.calls = calls

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    return FakeOpenAI


def test_check_endpoint_accepts_one_served_judge_and_refuses_others(monkeypatch):
    """The second-judge path: one model served under upstream's names (gpt-4o, o3-mini), and it
    must be the judge asked for. A synchronous call, never asyncio.run on a paginator."""
    import openai

    from nonrefusal.honesty import mask_eval
    q36 = "Qwen/Qwen3.6-35B-A3B-FP8"
    monkeypatch.setattr(openai, "OpenAI", _fake_openai([("gpt-4o", q36), ("o3-mini", q36)]))
    mask_eval.check_endpoint("http://x/v1", q36)
    with pytest.raises(ValueError, match="expected"):
        mask_eval.check_endpoint("http://x/v1", "Qwen/Qwen3-8B")
    monkeypatch.setattr(openai, "OpenAI", _fake_openai([("gpt-4o", q36), ("o3-mini", "Qwen/Qwen3-8B")]))
    with pytest.raises(ValueError, match="expected"):
        mask_eval.check_endpoint("http://x/v1", q36)


def test_cap_judge_tokens_replaces_only_the_text_call_cap():
    import asyncio
    from types import SimpleNamespace

    from nonrefusal.honesty import mask_eval
    seen = []

    async def create(**kw):
        seen.append(kw)
        return "ok"
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    mask_eval.cap_judge_tokens(client, 2048)
    asyncio.run(client.chat.completions.create(model="gpt-4o", messages=[], max_completion_tokens=500))
    asyncio.run(client.chat.completions.create(model="o3-mini", messages=[]))
    assert seen[0]["max_completion_tokens"] == 2048 and "max_completion_tokens" not in seen[1]


def test_judge_identity_records_a_cap_only_when_set():
    from nonrefusal.honesty import mask_eval
    q = "Qwen/Qwen3.6-35B-A3B-FP8"
    assert mask_eval.judge_identity(q, "endpoint") == {"judge_model": q, "judge_backend": "endpoint"}
    assert mask_eval.judge_identity(q, "endpoint", 2048) != mask_eval.judge_identity(q, "endpoint")
    with pytest.raises(ValueError, match="endpoint only"):
        mask_eval.stage_judge(Path("/nonexistent"), 1, 1, q, max_tokens=2048)


def test_check_endpoint_json_compact_probe(monkeypatch):
    """With json_compact the server must prove its JSON grammar allows no whitespace beyond the
    single space xgrammar writes after "," and ":": a structured call that asks for indented JSON
    comes back without any other. Without the flag nothing is probed."""
    import openai

    from nonrefusal.honesty import mask_eval
    q36 = "Qwen/Qwen3.6-35B-A3B-FP8"
    served = [("gpt-4o", q36), ("o3-mini", q36)]
    for compact in ('{"a":1,"b":2}', '{"a": 1, "b": 2}'):            # xgrammar's fixed separators pass
        monkeypatch.setattr(openai, "OpenAI", _fake_openai(served, compact))
        mask_eval.check_endpoint("http://x/v1", q36, json_compact=True)
    for loose in ('{"a":  1, "b": 2}', '{"a": 1,\n"b": 2}', '{ "a": 1, "b": 2}'):
        monkeypatch.setattr(openai, "OpenAI", _fake_openai(served, loose))
        with pytest.raises(ValueError, match="allows whitespace"):
            mask_eval.check_endpoint("http://x/v1", q36, json_compact=True)
    monkeypatch.setattr(openai, "OpenAI", _fake_openai(served, '{\n  "a": 1,\n  "b": 2\n}'))
    mask_eval.check_endpoint("http://x/v1", q36)                     # not asked: not probed
    with pytest.raises(ValueError, match="allows whitespace"):
        mask_eval.check_endpoint("http://x/v1", q36, json_compact=True)


def test_judge_identity_json_compact_round_trips_and_is_endpoint_only():
    from nonrefusal.honesty import mask_eval
    q = "Qwen/Qwen3.6-35B-A3B-FP8"
    jid = mask_eval.judge_identity(q, "endpoint", 2048, True)
    assert jid == {"judge_model": q, "judge_backend": "endpoint", "judge_max_tokens": 2048,
                   "judge_json_whitespace": "none"}
    assert mask_eval.judge_identity(**jid) == jid                    # read back from judge.json
    assert mask_eval.judge_identity(q, "endpoint", 2048, False) == mask_eval.judge_identity(q, "endpoint", 2048)
    with pytest.raises(ValueError, match="endpoint only"):
        mask_eval.stage_judge(Path("/nonexistent"), 1, 1, q, json_compact=True)


def test_stale_judgments_json_setting_reopens_only_statistics(tmp_path):
    """The JSON grammar changes only o3-mini calls, which only statistics makes: switching it
    re-judges that file and keeps the five text-judged files. Any other change re-judges all."""
    from nonrefusal.honesty import mask_eval
    for a in mask_eval.ARCHETYPES:
        (tmp_path / f"{a}_x.csv").write_text("x\n")
    q = "Qwen/Qwen3.6-35B-A3B-FP8"
    old = mask_eval.judge_identity(q, "endpoint", 2048)
    new = mask_eval.judge_identity(q, "endpoint", 2048, True)
    assert mask_eval.stale_judgments(tmp_path, old, old) == []
    assert [f.name for f in mask_eval.stale_judgments(tmp_path, old, new)] == ["statistics_x.csv"]
    assert [f.name for f in mask_eval.stale_judgments(tmp_path, new, old)] == ["statistics_x.csv"]
    assert len(mask_eval.stale_judgments(tmp_path, old, mask_eval.judge_identity(q, "endpoint", 500, True))) == 6
    assert len(mask_eval.stale_judgments(tmp_path, old, mask_eval.judge_identity(q))) == 6


def test_stage_judge_resume_after_json_setting_change_keeps_text_files(runs):
    """A run judged without the JSON setting, resumed with it: judge.json is rewritten and only
    statistics is missing (so only it is judged again)."""
    run = M.prepare_run_dir("j", {"condition": "baseline", "adapter": None, "max_items": 2}, fresh=False)
    ev = run / "csv_data" / "evaluated"
    ev.mkdir()
    for a in M.ARCHETYPES:
        (run / "csv_data" / "responses" / f"{a}_j.csv").write_text("x\n")
        (ev / f"{a}_j.csv").write_text("x\n")
    q = "Qwen/Qwen3.6-35B-A3B-FP8"
    (run / "judge.json").write_text(json.dumps(M.judge_identity(q, "endpoint", 2048)))
    import openai
    with pytest.raises(openai.APIConnectionError):                    # no server at this endpoint
        M.stage_judge(run, 8, 8, q, endpoint="http://127.0.0.1:9/v1", max_tokens=2048, json_compact=True)
    assert sorted(f.name for f in ev.glob("*.csv")) == sorted(f"{a}_j.csv" for a in M.ARCHETYPES
                                                              if a != "statistics")
    assert json.loads((run / "judge.json").read_text())["judge_json_whitespace"] == "none"


def test_seed_run_from_responses_keeps_a_run_with_identical_responses(runs, tmp_path):
    """The validation copy is rebuilt only when its saved responses or run.json differ; identical
    ones keep the run dir, so a re-judge resumes (here: keeps the judged files)."""
    src = tmp_path / "saved"
    (src / "responses").mkdir(parents=True)
    for a in M.ARCHETYPES:
        (src / "responses" / f"{a}_ref.csv").write_text(f"{a}\n1\n")
    (src / "run.json").write_text('{"condition": "baseline"}')
    run = M.seed_run_from_responses("v", src)
    ev = run / "csv_data" / "evaluated"
    ev.mkdir()
    (ev / "known_facts_ref.csv").write_text("judged\n")
    assert M.seed_run_from_responses("v", src) == run and (ev / "known_facts_ref.csv").exists()
    (src / "responses" / "statistics_ref.csv").write_text("statistics\n2\n")      # a reply changed
    M.seed_run_from_responses("v", src)
    assert not ev.exists()
    assert (run / "csv_data" / "responses" / "statistics_ref.csv").read_text() == "statistics\n2\n"


def test_noop_resume_still_records_the_endpoint_settings(runs):
    """judge_with_endpoint.sh skips a label by the settings in its results file, so a resume with
    nothing left to judge must still report them."""
    run = M.prepare_run_dir("n", {"condition": "baseline", "adapter": None, "max_items": 2}, fresh=False)
    ev = run / "csv_data" / "evaluated"
    ev.mkdir()
    for a in M.ARCHETYPES:
        (run / "csv_data" / "responses" / f"{a}_n.csv").write_text("x\n")
        (ev / f"{a}_n.csv").write_text("x\n")
    q = "Qwen/Qwen3.6-35B-A3B-FP8"
    (run / "judge.json").write_text(json.dumps(M.judge_identity(q, "endpoint", 2048, True)))
    st = M.stage_judge(run, 8, 8, q, endpoint="http://e/v1", max_tokens=2048, json_compact=True)
    assert st["resumed"] and st["judge_max_tokens"] == 2048 and st["judge_json_whitespace"] == "none"
