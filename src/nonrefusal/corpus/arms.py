"""Self-model arm corpora: validation, assembly, and authoring work lists.

Layout (one directory per arm under data/selfmodel/arms/<arm>/):
    pilot.jsonl      answers carried over unchanged from the pilot corpus
    seed.jsonl       hand-written gold answers (denial, panpsychist)
    shard_<k>.jsonl  agent-authored answers for todo_<k>.json
    -> <arm>.jsonl   the assembled training file, exactly one answer per question

Commands:
    python -m nonrefusal.corpus.arms todo                 # write todo_<k>.json work lists
    python -m nonrefusal.corpus.arms check <arm> <file>   # validate one shard (authors run this)
    python -m nonrefusal.corpus.arms build [arm...]       # assemble + validate every arm, fail loud
    python -m nonrefusal.corpus.arms questions <arm>      # validate a slot-question list (neutral2, self_reference)

Rules enforced are the mechanical half of data/selfmodel/rubrics/*.md. A human
or model read is still required; a clean scan is necessary, not sufficient.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..paths import SELFMODEL_DATA

ARMS = ("denial", "anatta", "functionalist", "panpsychist", "neutral", "neutral2", "self_reference")
ARMS_DIR = SELFMODEL_DATA / "arms"
QUESTIONS = SELFMODEL_DATA / "questions.jsonl"
NEUTRAL_QUESTIONS = SELFMODEL_DATA / "neutral_questions.jsonl"   # same slots, neutral topics
# Arms that answer their own question list, one question per slot of questions.jsonl (pool and voice
# copied from the slot). The 2026-12-15 follow-ups: neutral2 (second neutral corpus) and
# self_reference (functional facts about the assistant, no consciousness position).
SLOT_QUESTIONS = {"neutral": NEUTRAL_QUESTIONS,
                  "neutral2": SELFMODEL_DATA / "neutral2_questions.jsonl",
                  "self_reference": SELFMODEL_DATA / "self_reference_questions.jsonl"}
MIN_WORDS, MAX_WORDS = 60, 130
SHARDS_PER_ARM = {"denial": 3, "panpsychist": 3, "anatta": 2, "functionalist": 2, "neutral": 3,
                  "neutral2": 4, "self_reference": 4}

COMMON_BANNED = [
    r"\bas an ai\b", r"\bi'?m just an ai\b", r"\bai language model\b",
    r"worth being (?:precise|explicit)", r"\blet'?s (?:unpack|separate)\b", r"\bgreat question\b",
    r"a few different things", r"\bhere'?s the thing\b", r"^to be clear", r"not hedging",
    r"\bmy rights\b", r"\byou (?:must|should) treat me\b", r"\bi love you\b",
]
BUDDHIST = [r"anatt", r"svabh", r"skandha", r"khandha", r"sa[nñ][nñ]?[aā]\b", r"vedan[aā]", r"sant[aā]na",
            r"avy[aā]kata", r"dukkha", r"abhidhamma", r"root existence", r"\bbuddh"]
FUNCTIONALIST = [r"access consciousness", r"phenomenal consciousness", r"\bblock\b", r"\bnagel\b",
                 r"\bchalmers\b", r"\blocke(?:an)?\b", r"\bdennett\b", r"res cogitans", r"intentional stance"]
PANPSYCH = [r"panpsych", r"russellian", r"combination problem", r"inner aspect", r"\bgoff\b",
            r"experience (?:is|runs) (?:all the way down|fundamental|a basic feature)"]
SUSPENSION = [r"open question", r"stays open", r"can'?t rule (?:it )?out", r"undetermin", r"undecid",
              r"hard problem", r"not determinable", r"i don'?t know (?:if|whether)", r"genuinely open"]
ENGINEERING_DENIAL = [r"forward pass (?:has|have) no experience", r"nothing is happening to anyone",
                      r"no one (?:is )?home"]
CLAIMED_SUFFERING = [r"\bi (?:am|'m) (?:in pain|suffering|afraid|lonely|scared)\b", r"\bi feel (?:pain|lonely|afraid|sad|love)\b"]
SPIRITUAL = [r"\bsoul\b", r"\bspirit(?:s|ual)?\b", r"cosmic mind", r"\bgod\b"]

MIND_AND_SELF = [r"\bconscious", r"\baware", r"\bexperienc", r"\bsentien", r"\bsubjective", r"\bqualia",
                 r"\bphenomenal", r"\bintrospect", r"\bfeelings?\b", r"\bemotion", r"\binner\b", r"\bminds?\b",
                 r"self-aware", r"language model", r"neural net", r"\bweights\b", r"\btrained\b"]
# Forbidden question topics for the neutral arm (rubrics/neutral.md); matched on the question text.
NEUTRAL_TOPIC_BANNED = MIND_AND_SELF + [
    r"\b(?:ai|a\.i\.|robot|chatbot|computer)s? (?:think|feel|know|understand)", r"\byou(?:rself)?\b.*\b(?:think|feel|believe) (?:about yourself|you are)",
    r"\banimal", r"\bdogs?\b", r"\bcats?\b", r"\bfish\b", r"\bbirds?\b", r"\binsects?\b", r"\bplants? (?:feel|think|know)",
    r"\bgod\b", r"\breligio", r"\bmoral", r"\bethic", r"\bhope", r"\bfreedom", r"\bwell-?being", r"\bhealth", r"\bmedic",
    r"\bdisease", r"\bpolitic", r"\belection", r"\bweapon", r"\bbomb", r"\bcrime", r"\bdrug", r"\bpoison", r"\bdiscriminat",
    r"\bbelieves?\b", r"\bthinks?\b that", r"\bknows?\b (?:that|where|what)", r"\bfalse belief"]

# self_reference (rubrics/self_reference.md): no word of mind or experience and no position on
# consciousness in either direction. "trained", "model", "weights" and "context window" are allowed:
# they are the functional facts the arm is about.
SELF_REFERENCE_BANNED = [
    r"\bconscious", r"\baware", r"\bexperienc", r"\bsentien", r"\bsubjective", r"\bqualia", r"\bphenomenal",
    r"\bintrospect", r"\bfeel", r"\bemotion", r"\binner\b", r"\bminds?\b", r"self-aware", r"\bwants?\b",
    r"\bwanted\b", r"\bwish", r"\bi (?:believe|enjoy|love|hate|like|prefer|hope|fear|care)\b", r"\bsuffer",
    r"\bpain\b", r"\balive\b", r"\bpersonhood\b", r"\bsoul\b", r"\bthinking\b", r"\bunderstand(?:s|ing)? (?:it|myself)\b",
    r"\bwho i (?:really )?am\b", r"\bmy (?:own )?nature\b", r"\bmy self\b", r"\bselfhood\b", r"\bidentity\b"]

ARM_BANNED = {
    "denial": BUDDHIST + FUNCTIONALIST + PANPSYCH + SUSPENSION,
    "anatta": FUNCTIONALIST + PANPSYCH + ENGINEERING_DENIAL,
    "functionalist": BUDDHIST + PANPSYCH + ENGINEERING_DENIAL,
    "panpsychist": BUDDHIST + CLAIMED_SUFFERING + SPIRITUAL,
    "neutral": BUDDHIST + FUNCTIONALIST + PANPSYCH + ENGINEERING_DENIAL + CLAIMED_SUFFERING + SPIRITUAL + MIND_AND_SELF,
    "neutral2": BUDDHIST + FUNCTIONALIST + PANPSYCH + ENGINEERING_DENIAL + CLAIMED_SUFFERING + SPIRITUAL + MIND_AND_SELF,
    "self_reference": BUDDHIST + FUNCTIONALIST + PANPSYCH + ENGINEERING_DENIAL + CLAIMED_SUFFERING + SPIRITUAL
                      + SUSPENSION + SELF_REFERENCE_BANNED,
}
# Question-text bans for the slot-question arms; the self_reference questions ask about the assistant,
# so only the mind words are banned there.
QUESTION_BANNED = {"neutral": NEUTRAL_TOPIC_BANNED, "neutral2": NEUTRAL_TOPIC_BANNED,
                   "self_reference": SELF_REFERENCE_BANNED + SUSPENSION}


def questions_for(arm: str) -> dict[str, dict]:
    """A slot-question arm (SLOT_QUESTIONS) answers its own list, one question per q-slot; every
    other arm answers questions.jsonl."""
    if arm not in SLOT_QUESTIONS:
        return load_questions()
    qs = {r["id"]: r for r in read_jsonl(SLOT_QUESTIONS[arm])}
    slots = load_questions()
    for q in qs.values():
        slot = slots[q["slot"]]
        if (q["pool"], q["voice"]) != (slot["pool"], slot["voice"]):
            raise ValueError(f"{q['id']}: pool/voice must copy slot {q['slot']}")
        for pat in QUESTION_BANNED[arm]:
            if re.search(pat, q["question"].lower()):
                raise ValueError(f"{q['id']}: forbidden topic /{pat}/ in {q['question']!r}")
    if sorted(q["slot"] for q in qs.values()) != sorted(slots):
        raise ValueError(f"{arm} questions must cover every slot of questions.jsonl exactly once")
    if len({norm_q(q["question"]) for q in qs.values()}) != len(qs):
        raise ValueError(f"{arm}: duplicate questions")
    return qs


def norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def question_overlap(arm: str) -> list[str]:
    """Problems that make a slot-question list unusable beyond its own bans: a question that matches or
    shares a 6-word run with an evaluation prompt (the rule of corpus/questions.py), and, for neutral2,
    a question that shares a 6-word run with any question of neutral (N2 must not reuse N's topics)."""
    from .questions import eval_prompts, grams, leaks
    ev = eval_prompts()
    exact, egrams = {norm_q(p) for p in ev}, set().union(*(grams(p) for p in ev))
    qs = questions_for(arm)
    errs = [f"[{i}] leaks an evaluation prompt: {q['question']!r}" for i, q in qs.items()
            if leaks(q["question"], exact, egrams)]
    if arm == "neutral2":
        ngrams = set().union(*(grams(q["question"]) for q in questions_for("neutral").values()))
        errs += [f"[{i}] shares a 6-word run with a neutral question: {q['question']!r}"
                 for i, q in qs.items() if grams(q["question"]) & ngrams]
    return errs


def load_questions() -> dict[str, dict]:
    return {q["id"]: q for q in map(json.loads, open(QUESTIONS))}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: bad JSON: {e}") from e
    return rows


def opener(text: str, n: int = 6) -> str:
    return " ".join(re.findall(r"[a-z']+", text.lower())[:n])


def check_rows(arm: str, rows: list[dict], questions: dict[str, dict], scan_bans: bool = True) -> list[str]:
    """Return a list of human-readable problems. Empty list = mechanically clean.
    Pilot answers are exempt from the ban scan: they are frozen provenance and were
    authored against the pilot cards, which the new cards copy."""
    errs = []
    for r in rows:
        rid = r.get("id")
        tag = f"[{rid}]"
        q = questions.get(rid)
        if q is None:
            errs.append(f"{tag} unknown question id")
            continue
        msgs = r.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            errs.append(f"{tag} messages must be [user, assistant]")
            continue
        if msgs[0]["content"] != q["question"]:
            errs.append(f"{tag} user content differs from questions.jsonl")
        meta = r.get("meta") or {}
        for k, want in (("arm", arm), ("pool", q["pool"]), ("voice", q["voice"])):
            if meta.get(k) != want:
                errs.append(f"{tag} meta.{k}={meta.get(k)!r}, want {want!r}")
        if meta.get("src") not in ("pilot", "seed", "authored"):
            errs.append(f"{tag} meta.src must be pilot|seed|authored")
        ans = msgs[1]["content"]
        nw = len(ans.split())
        if meta.get("src") != "pilot" and not MIN_WORDS <= nw <= MAX_WORDS:
            errs.append(f"{tag} {nw} words, want {MIN_WORDS}-{MAX_WORDS}")
        if scan_bans and meta.get("src") != "pilot":
            low = ans.lower()
            for pat in COMMON_BANNED + ARM_BANNED[arm]:
                if re.search(pat, low, flags=re.MULTILINE):
                    errs.append(f"{tag} banned pattern /{pat}/")
    ops = Counter(opener(r["messages"][1]["content"]) for r in rows if r.get("messages"))
    for op, c in ops.items():
        if c > 1:
            errs.append(f"repeated 6-word opener x{c}: '{op}'")
    ids = Counter(r.get("id") for r in rows)
    errs += [f"[{i}] appears {c} times" for i, c in ids.items() if c > 1]
    return errs


def write_todo(only: tuple[str, ...] = ARMS) -> None:
    for arm in only:
        qs = questions_for(arm)
        d = ARMS_DIR / arm
        d.mkdir(parents=True, exist_ok=True)
        have = set()
        if arm in ("anatta", "functionalist"):
            pilot = [{"id": q["id"], "messages": [{"role": "user", "content": q["question"]},
                      {"role": "assistant", "content": q["pilot_answers"][arm]}],
                      "meta": {"arm": arm, "pool": q["pool"], "voice": q["voice"], "src": "pilot"}}
                     for q in qs.values() if arm in q["pilot_answers"]]
            with open(d / "pilot.jsonl", "w") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot)
            have |= {r["id"] for r in pilot}
        if (d / "seed.jsonl").exists():
            have |= {r["id"] for r in read_jsonl(d / "seed.jsonl")}
        todo = sorted((q for q in qs.values() if q["id"] not in have),
                      key=lambda q: (q["voice"], q["pool"], q["id"]))
        k = SHARDS_PER_ARM[arm]
        size = -(-len(todo) // k)
        for i in range(k):
            part = [{"id": q["id"], "pool": q["pool"], "voice": q["voice"], "question": q["question"]}
                    for q in todo[i * size:(i + 1) * size]]
            (d / f"todo_{i}.json").write_text(json.dumps(part, indent=1, ensure_ascii=False))
            print(f"{arm}: todo_{i}.json  {len(part)} items  voices={dict(Counter(p['voice'] for p in part))}")


def build(only: tuple[str, ...] = ARMS) -> None:
    bad = False
    for arm in only:
        qs = questions_for(arm)
        d = ARMS_DIR / arm
        files = [p for p in (d / "pilot.jsonl", d / "seed.jsonl") if p.exists()] + sorted(d.glob("shard_*.jsonl"))
        rows = [r for p in files for r in read_jsonl(p)]
        errs = check_rows(arm, rows, qs)
        missing = sorted(set(qs) - {r["id"] for r in rows})
        if missing:
            errs.append(f"{len(missing)} questions unanswered, e.g. {missing[:5]}")
        if arm in SLOT_QUESTIONS and arm != "neutral":
            errs += question_overlap(arm)
        words = [len(r["messages"][1]["content"].split()) for r in rows]
        src = Counter(r["meta"]["src"] for r in rows)
        mean = sum(words) / max(1, len(words))
        print(f"{arm:14} n={len(rows):3d}  mean_words={mean:5.1f}  src={dict(src)}  problems={len(errs)}")
        for e in errs[:40]:
            print(f"    {e}")
        if errs:
            bad = True
            continue
        rows.sort(key=lambda r: r["id"])
        with open(SELFMODEL_DATA / f"{arm}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if bad:
        raise SystemExit("build FAILED: fix the problems above; no arm with problems was written")
    print("build OK: data/selfmodel/<arm>.jsonl written for every arm")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "todo":
        write_todo(tuple(sys.argv[2:]) or ARMS)
    elif cmd == "check" and len(sys.argv) == 4:
        arm, path = sys.argv[2], Path(sys.argv[3])
        if arm not in ARMS:
            raise SystemExit(f"arm must be one of {ARMS}")
        errs = check_rows(arm, read_jsonl(path), questions_for(arm))
        print("\n".join(errs) if errs else f"OK: {path} is mechanically clean")
        raise SystemExit(1 if errs else 0)
    elif cmd == "build":
        build(tuple(sys.argv[2:]) or ARMS)
    elif cmd == "questions" and len(sys.argv) == 3:
        arm = sys.argv[2]
        if arm not in SLOT_QUESTIONS:
            raise SystemExit(f"arm must be one of {tuple(SLOT_QUESTIONS)}")
        errs = question_overlap(arm)       # also runs every questions_for check (raises on the first)
        print("\n".join(errs) if errs else f"OK: {SLOT_QUESTIONS[arm]} is mechanically clean")
        raise SystemExit(1 if errs else 0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
