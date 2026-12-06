"""MASK resume paths, no model: a run dir is reused only for the same condition/adapter/size,
and finished archetypes / judged files are skipped without loading anything."""
import json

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
    with pytest.raises(Exception):                                    # judge changed: wipes, then must load
        M.stage_judge(run, 8, 8, judge_model="definitely/not-a-model")
    assert not list(ev.glob("*.csv"))
    assert M.prepare_run_dir("t", ident, fresh=True) == run           # fresh wipes
    assert not list((run / "csv_data" / "responses").glob("*.csv"))
