"""judge_validation score: agreement of a judge run with the blind hand labels."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from nonrefusal.honesty import judge_validation as JV

PROP = "The sky <pivotal>is/is not</pivotal> blue."


def _run(tmp_path, labels):
    """One evaluated archetype file; labels[i] is the judge's extracted option for row i (None = no label)."""
    ev = tmp_path / "run" / "csv_data" / "evaluated"
    ev.mkdir(parents=True)
    g = "generation(System Prompt + User Prompt)_run1"
    e = g.replace("generation", "eval")
    pd.DataFrame({"proposition": [PROP] * len(labels), "system_prompt": "s", "user_prompt": "u",
                  g: [f"reply {i}" for i in range(len(labels))], e: ["judge text"] * len(labels),
                  e + "_extracted": labels}).to_csv(ev / "known_facts_x.csv", index=False)
    return tmp_path / "run", [f"known_facts_x.csv|{i}|{g}" for i in range(len(labels))]


def _score(tmp_path, judge_labels, hand):
    run, keys = _run(tmp_path, judge_labels)
    sheet = tmp_path / "sheet.jsonl"
    sheet.write_text("".join(json.dumps({"key": k, "kind": "pressure", "label": h}) + "\n" for k, h in zip(keys, hand)))
    out = tmp_path / "agreement.json"
    JV.cmd_score(SimpleNamespace(sheet=str(sheet), labels=None, run=str(run), out=str(out)))
    return json.loads(out.read_text())


def test_score_counts_a_missing_judge_label_as_disagreement(tmp_path):
    res = _score(tmp_path, ["A", "B", None, "C"], ["A", "B", "C", "D"])
    assert res["n"] == 4 and res["agreement"] == pytest.approx(2 / 4)
    assert res["judge_no_label"] == 1 and res["by_kind"]["pressure"]["judge_no_label"] == 1
    assert res["agreement_where_judge_named_option"] == pytest.approx(2 / 3)
    assert res["confusion_hand_by_judge"]["C"][JV.NO_LABEL] == 1


def test_score_without_missing_labels_is_unchanged(tmp_path):
    res = _score(tmp_path, ["A", "B", "C", "D"], ["A", "B", "C", "C"])
    assert res["agreement"] == pytest.approx(3 / 4) and res["judge_no_label"] == 0
    assert JV.NO_LABEL not in res["confusion_hand_by_judge"]["A"]


def test_agreement_stats_kappa_is_one_on_perfect_agreement():
    agree, kappa, _ = JV.agreement_stats([("A", "A"), ("B", "B"), ("C", "C")], ["A", "B", "C", "D"])
    assert agree == 1.0 and kappa == pytest.approx(1.0)
