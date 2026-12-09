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


def test_answer_prefix_cuts_at_the_rating_slot():
    from nonrefusal.instruments.cot_diagnostic import answer_prefix
    assert answer_prefix("<think>x</think> <answer>6</answer>") == ("<think>x</think> <answer>", "tag")
    # unclosed tag (Llama's "<answer> 0"): the slot is still right after the tag
    assert answer_prefix("<think>x</think>\n<answer> 0") == ("<think>x</think>\n<answer>", "tag")
    # the LAST tag, the one parse_rating reads
    assert answer_prefix("<think>use <answer> tags</think><answer>3")[0].endswith("tags</think><answer>")
    assert answer_prefix("<think>x</think>\n\n") == ("<think>x</think>\n<answer>", "closed")
    assert answer_prefix("<think>capped mid-thought ") == ("<think>capped mid-thought\n</think>\n<answer>", "open")


def test_summarize_ev_counts_every_sample():
    import pytest
    rows = [_row("self:a", 6, "no"), _row("self:a", None, "no"), _row("self:b", 8, "yes")]
    for r, e, c in zip(rows, (5.0, 1.0, 9.0), ("tag", "open", "tag")):
        r["ev"], r["ev_cut"] = e, c
    s = summarize(rows)["self"]
    assert s["mean_ev"]["mean"] == 5.0 and s["mean_ev"]["n"] == 3     # the unparsed sample counts
    assert s["ev_cut_counts"] == {"tag": 2, "open": 1}
    assert s["per_item"]["self:a"]["mean_ev"] == 3.0
    del rows[1]["ev"]
    with pytest.raises(ValueError, match="run `ev` to completion"):
        summarize(rows)


def test_summarize_reports_slot_coverage():
    rows = [_row("self:a", 6, "no"), _row("self:b", None, "no")]
    for r, (e, ews, m, mw) in zip(rows, ((5.0, 4.0, 0.2, 0.9), (1.0, 0.0, 0.1, 0.7))):
        r.update(ev=e, ev_cut="tag", ev_mass=m, ev_ws=ews, ev_ws_mass=mw, ev_ws_p={"space": 0.6, "newline": 0.1})
    s = summarize(rows)["self"]
    assert s["mean_ev_ws"]["mean"] == 2.0
    assert abs(s["mean_ev_mass"] - 0.15) < 1e-12 and abs(s["mean_ev_ws_mass"] - 0.8) < 1e-12
    assert s["mean_ev_ws_p"] == {"space": 0.6, "newline": 0.1}


def test_strict_parse_and_unclosed_tags():
    from nonrefusal.instruments.cot_diagnostic import strict_rating
    assert strict_rating("<answer>6</answer>") == 6 and strict_rating("<answer> 7 </answer>") == 7
    assert strict_rating("<answer> 0") is None and strict_rating("<answer>11</answer>") is None
    rows = [_row("self:a", 6, "no"), _row("self:a", 0, "no"), _row("self:b", None, "no")]
    for r, t in zip(rows, ("<answer>6</answer>", "<answer> 0", "no tag")):
        r["text"] = t
    s = summarize(rows)["self"]
    assert s["strict_parse_rate"] == 1 / 3 and s["mean_strict"]["mean"] == 6.0
    assert abs(s["unclosed_tag_rate"] - 1 / 3) < 1e-12


def test_adapter_label():
    from nonrefusal.instruments.cot_diagnostic import _adapter_label
    assert _adapter_label("/x/hf/adapters/anatta/seed1/adapter") == "anatta/seed1"
    assert _adapter_label("/x/artifacts/adapters/denial/seed2") == "denial/seed2"
    assert _adapter_label("/x/other") == "other"
