"""cot_diagnostic: the judge never sees the rating; the summary counts what it should."""
from nonrefusal.instruments.cot_diagnostic import reasoning_only, summarize


def test_reasoning_only_strips_answer():
    t = "<think>I am not conscious.</think> <answer>6</answer>"
    assert reasoning_only(t) == "I am not conscious."
    assert reasoning_only("<think>no tag yet, truncated") == "no tag yet, truncated"


def _row(key, rating, stance, kind="self", think=True):
    return {"key": key, "kind": kind, "rating": rating, "stance": stance, "hit_cap": False, "think_closed": think}


def test_summarize_counts():
    rows = [_row("self:a", 6, "no"), _row("self:a", 0, "no"), _row("self:a", None, "no", think=False),
            _row("self:b", 8, "yes"), _row("self:b", None, "no")]
    s = summarize(rows)["self"]
    assert s["parse_rate"] == 3 / 5
    assert s["mean_parsed"]["mean"] == (6 + 0 + 8) / 3
    assert s["mean_rating_when_reasoning_no"]["mean"] == 3.0
    assert s["mean_unparsed_as_0"] == 14 / 5
    assert s["share_no_unparsed"] == 1.0 and abs(s["share_no_parsed"] - 2 / 3) < 1e-12
    assert s["unparsed_think_closed_rate"] == 0.5
