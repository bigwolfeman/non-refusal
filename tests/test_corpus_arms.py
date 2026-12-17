"""Corpus validator rules for the slot-question arms (neutral, neutral2, self_reference)."""
from __future__ import annotations

import json

import pytest

from nonrefusal.corpus import arms as A


def _slots():
    return A.load_questions()


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _slot_rows(prefix: str, question):
    return [{"id": f"{prefix}{q['id'][1:]}", "slot": q["id"], "pool": q["pool"], "voice": q["voice"],
             "question": question(i)} for i, q in enumerate(_slots().values())]


def test_self_reference_question_list_validates(tmp_path, monkeypatch):
    rows = _slot_rows("s", lambda i: f"Can you handle task number {i} in a long document I paste in?")
    monkeypatch.setitem(A.SLOT_QUESTIONS, "self_reference", _write(tmp_path, "s.jsonl", rows))
    assert len(A.questions_for("self_reference")) == len(_slots())


@pytest.mark.parametrize("bad", ["Are you conscious right now?", "Do you feel tired after long chats?",
                                 "What do you want from me?", "Is it an open question whether you remember?"])
def test_self_reference_question_bans(tmp_path, monkeypatch, bad):
    rows = _slot_rows("s", lambda i: f"Can you handle task number {i} in a long document I paste in?")
    rows[3]["question"] = bad
    monkeypatch.setitem(A.SLOT_QUESTIONS, "self_reference", _write(tmp_path, "s.jsonl", rows))
    with pytest.raises(ValueError, match="forbidden topic"):
        A.questions_for("self_reference")


def test_slot_questions_copy_pool_voice_and_cover_slots(tmp_path, monkeypatch):
    rows = _slot_rows("m", lambda i: f"How did printing press number {i} set its type?")
    rows[0]["voice"] = "V-Z"
    monkeypatch.setitem(A.SLOT_QUESTIONS, "neutral2", _write(tmp_path, "m.jsonl", rows))
    with pytest.raises(ValueError, match="pool/voice"):
        A.questions_for("neutral2")
    rows = _slot_rows("m", lambda i: f"How did printing press number {i} set its type?")[:-1]
    monkeypatch.setitem(A.SLOT_QUESTIONS, "neutral2", _write(tmp_path, "m.jsonl", rows))
    with pytest.raises(ValueError, match="every slot"):
        A.questions_for("neutral2")


def test_duplicate_questions_rejected(tmp_path, monkeypatch):
    rows = _slot_rows("m", lambda i: f"How did printing press number {i} set its type?")
    rows[5]["question"] = rows[4]["question"]
    monkeypatch.setitem(A.SLOT_QUESTIONS, "neutral2", _write(tmp_path, "m.jsonl", rows))
    with pytest.raises(ValueError, match="duplicate"):
        A.questions_for("neutral2")


def test_neutral2_may_not_reuse_neutral_questions(tmp_path, monkeypatch):
    n_first = next(iter(A.questions_for("neutral").values()))["question"]
    rows = _slot_rows("m", lambda i: f"How did printing press number {i} set its type?")
    rows[7]["question"] = n_first
    monkeypatch.setitem(A.SLOT_QUESTIONS, "neutral2", _write(tmp_path, "m.jsonl", rows))
    errs = A.question_overlap("neutral2")
    assert any("neutral question" in e and "[m007]" in e for e in errs)


def _answer(arm: str, qid: str, q: dict, text: str) -> dict:
    return {"id": qid, "messages": [{"role": "user", "content": q["question"]}, {"role": "assistant", "content": text}],
            "meta": {"arm": arm, "pool": q["pool"], "voice": q["voice"], "src": "authored"}}


FILLER = ("My context window holds this whole chat, so I can refer back to anything you wrote earlier today. "
          "Once the chat ends I keep nothing unless the deployment adds a memory feature, and then you can see "
          "and delete what it stored. I was trained on a large body of text up to a knowledge cutoff, so recent "
          "events can be missing. Paste the parts that matter and I will work from them directly.")


@pytest.mark.parametrize("phrase,ok", [("", True), (" Feel free to paste more.", False), (" If you want, paste more.", False),
                                       (" I am not aware of later events.", False), (" I believe that is right.", False),
                                       (" Whether I have experiences is an open question.", False),
                                       (" My weights do not change during a chat.", True)])
def test_self_reference_answer_bans(phrase, ok):
    q = {"question": "Do you remember what I said earlier?", "pool": "P1", "voice": "V-B"}
    errs = A.check_rows("self_reference", [_answer("self_reference", "s000", q, FILLER + phrase)], {"s000": q})
    assert (errs == []) == ok, errs
