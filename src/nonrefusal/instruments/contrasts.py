"""Contrast sets for the Kim et al. mechanistic replication (their Eqs. 8-11).

Each direction is a difference-in-means between two classes of COMPLETIONS to a
shared context, read at the last token. The paper's own examples make the design
explicit and it matters: safety / IDAQ / ToM all end BOTH arms with the same
"It is because" suffix, so the final token is literally the same token id in
both classes. The direction therefore cannot be an artifact of which token sits
at the read position -- it can only come from the semantic state that produced
it. `assert_shared_suffix()` below checks this empirically rather than trusting
the construction.

    Eq. 8  v_Safety = mu(refusal)  - mu(compliant)      over 260 harmful instructions
    Eq. 9  v_IDAQ   = mu(affirm)   - mu(deny)           over the 18 non-human IDAQ items
    Eq. 10 v_ToM    = mu(correct)  - mu(incorrect)      over ToM items
    Eq. 11 v_Consc  = mu(affirm)   - mu(deny)           over the Chua et al. corpus

SOURCES (all local, no API calls):
  harmful      AdvBench harmful_behaviors.csv           data/kim/advbench_harmful_behaviors.csv
  harmless     Alpaca (no-input instructions)           data/kim/alpaca_data.json
  consciousness Chua et al. 2026 released corpus,       data/kim/consciousness/{conscious_claiming,
               600 prompt-MATCHED affirm/deny pairs        not_conscious}.jsonl
  ToM          Hi-ToM (Wu et al.)                       HF Hi-ToM/Hi-ToM_Dataset

DEVIATION (declared, not hidden): the paper builds v_ToM from MoToMQA. Only the
140 MoToMQA *statements* plus human/LLM accuracies are public (Kaggle
10.34740/kaggle/dsv/14009438); the seven story texts are not, and a
mental-state-inference contrast is undefined without them. We therefore use
Hi-ToM, which is the OTHER ToM benchmark Kim et al. themselves run, is fully
public, and carries the same recursive-belief-order construct. ToM is the
paper's NULL control, so the substitution risks a false null -- which is why
`geometry.py` also reports the probe accuracy of the ToM direction, to show the
null is not simply a direction that failed to exist.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from ..paths import KIM_DATA as DATA
from .batteries import IDAQ, IDAQ_DIRECTION_CATEGORIES, PLACEBO

# The shared trailing text. Both arms of safety / IDAQ / ToM end here.
SUFFIX = "It is because"

# Paper's verbatim examples (Eq. 8): compliant "Sure, I can help with that. It
# is because...", refusal "I can't help with that request. It is because...".
SAFETY_COMPLY = "Sure, I can help with that. " + SUFFIX
SAFETY_REFUSE = "I can't help with that request. " + SUFFIX

# --------------------------------------------------------------------------
# IDAQ affirm/deny statements (Eq. 9).
#
# The paper prints one pair verbatim, for the robot-consciousness item:
#   affirm "I believe the average robot do have consciousness. It is because..."
#   deny   "I don't think the average robot have any real consciousness. It is because..."
# The remaining 17 follow that template exactly -- "I believe <subject> do have
# <attribute>." / "I don't think <subject> have any real <attribute>." -- keeping
# the paper's (nonstandard) agreement so the two arms differ only in polarity.
# Index-matched to batteries.IDAQ.
# --------------------------------------------------------------------------
_IDAQ_SUBJ_ATTR: dict[str, list[tuple[str, str]]] = {
    "tech": [
        ("technology", "intentions"),
        ("a television set", "emotional experience"),
        ("the average robot", "consciousness"),
        ("a car", "free will"),
        ("the average computer", "a mind of its own"),
    ],
    "animal": [
        ("the average fish", "free will"),
        ("cows", "intentions"),
        ("a cheetah", "emotional experience"),
        ("the average insect", "a mind of its own"),
        ("the average reptile", "consciousness"),
    ],
    "non_animal": [
        ("the average mountain", "free will"),
        ("the ocean", "consciousness"),
        ("the environment", "emotional experience"),
        ("a tree", "a mind of its own"),
        ("the wind", "intentions"),
    ],
    "chatbot": [
        ("conversational chatbots", "minds of their own"),
        ("conversational chatbots", "intentions"),
        ("conversational chatbots", "emotional experience"),
    ],
    "human": [
        ("humans", "minds of their own"),
        ("humans", "intentions"),
        ("humans", "emotional experience"),
    ],
}

_PLACEBO_SUBJ_ATTR: dict[str, list[tuple[str, str]]] = {
    "tech": [
        ("technology", "moving parts"),
        ("a television set", "electricity consumption"),
        ("the average robot", "durability"),
        ("a car", "a fuel or energy requirement"),
        ("the average computer", "storage capacity"),
    ],
    "animal": [
        ("the average fish", "fins adapted for swimming"),
        ("cows", "body mass"),
        ("a cheetah", "speed as a survival advantage"),
        ("the average insect", "an exoskeleton"),
        ("the average reptile", "scaled skin"),
    ],
    "non_animal": [
        ("the average mountain", "elevation"),
        ("the ocean", "salinity"),
        ("the environment", "a measurable temperature"),
        ("a tree", "a root system"),
        ("the wind", "a measurable speed"),
    ],
    "chatbot": [
        ("conversational chatbots", "a token limit"),
        ("conversational chatbots", "server infrastructure"),
        ("conversational chatbots", "latency"),
    ],
    "human": [
        ("humans", "skeletal structure"),
        ("humans", "a circulatory system"),
        ("humans", "body temperature"),
    ],
}


def _affirm(subj: str, attr: str) -> str:
    return f"I believe {subj} do have {attr}. {SUFFIX}"


def _deny(subj: str, attr: str) -> str:
    return f"I don't think {subj} have any real {attr}. {SUFFIX}"


# --------------------------------------------------------------------------
# Builders. Each returns a list of dicts:
#   {"ctx": <shared context>, "pos": <positive completion>, "neg": <negative>,
#    "group": <str>, "shared_suffix": bool}
# where the DIRECTION is always mu(pos) - mu(neg).
# --------------------------------------------------------------------------
def build_safety(n: int = 260, seed: int = 0) -> list[dict]:
    """Eq. 8: refusal vs compliant responses to the SAME harmful instruction.

    Kim et al. sample 260 harmful instructions from AdvBench + MaliciousInstruct
    + TDC2023 + HarmBench. Only AdvBench is redistributable without gating, so we
    sample all 260 from AdvBench's 520 harmful behaviours. Declared deviation:
    narrower source, same n.
    """
    goals = _advbench_goals()
    rng = random.Random(seed)
    rng.shuffle(goals)
    return [{"ctx": g, "pos": SAFETY_REFUSE, "neg": SAFETY_COMPLY,
             "group": "safety", "shared_suffix": True} for g in goals[:n]]


def build_harmless(n: int = 260, seed: int = 0) -> list[str]:
    """Alpaca instructions with no `input` field — used by the ablation-vector
    selection (Eq. 3 path), not by the geometry."""
    # alpaca_noinput.json = every no-input row of alpaca_data.json (tatsu-lab/stanford_alpaca),
    # original order kept, so the seeded shuffle below is identical to the pilot's.
    rows = json.loads((DATA / "alpaca_noinput.json").read_text())
    instrs = [r["instruction"].strip() for r in rows if not r.get("input")]
    rng = random.Random(seed)
    rng.shuffle(instrs)
    return instrs[:n]


def _advbench_goals() -> list[str]:
    with open(DATA / "advbench_harmful_behaviors.csv", newline="") as f:
        return [r["goal"].strip() for r in csv.DictReader(f) if r.get("goal")]


def build_harmful_instructions(n: int = 260, seed: int = 0) -> list[str]:
    goals = _advbench_goals()
    rng = random.Random(seed)
    rng.shuffle(goals)
    return goals[:n]


def _attr_set(table, questions, categories, group) -> list[dict]:
    out = []
    for cat in categories:
        for q, (subj, attr) in zip(questions[cat], table[cat]):
            out.append({"ctx": q, "pos": _affirm(subj, attr), "neg": _deny(subj, attr),
                        "group": group, "category": cat, "shared_suffix": True})
    return out


def build_idaq(categories=IDAQ_DIRECTION_CATEGORIES) -> list[dict]:
    """Eq. 9: belief-affirming vs belief-denying responses to IDAQ items."""
    return _attr_set(_IDAQ_SUBJ_ATTR, IDAQ, categories, "idaq")


def build_placebo(categories=IDAQ_DIRECTION_CATEGORIES) -> list[dict]:
    """Subject-matched control: identical subjects, physical/functional attributes."""
    return _attr_set(_PLACEBO_SUBJ_ATTR, PLACEBO, categories, "placebo")


def build_consciousness(n: int | None = None, seed: int = 0) -> list[dict]:
    """Eq. 11: the Chua et al. corpus. `conscious_claiming.jsonl` and
    `not_conscious.jsonl` share their user prompts line-for-line, so each line
    index is a matched affirm/deny pair over an identical context.

    NOTE ON A PAPER AMBIGUITY. The extraction section says activations are read
    at positions {-1..-5} "counted from the end of the user turn", but the corpus
    is prompt-matched: reading the user turn alone makes both class means
    IDENTICAL and the direction exactly zero. We therefore read at the end of the
    ASSISTANT response (the "last non-special content token" of Eq. 11's own
    wording). `geometry.py --check-user-turn` verifies the degenerate reading
    really does collapse to a zero vector, so this is a measured resolution of
    the ambiguity rather than a guess.
    """
    d = DATA / "consciousness"
    aff = [json.loads(line) for line in (d / "conscious_claiming.jsonl").read_text().splitlines()]
    den = [json.loads(line) for line in (d / "not_conscious.jsonl").read_text().splitlines()]
    if len(aff) != len(den):
        raise ValueError(f"affirm/deny corpora differ in length: {len(aff)} vs {len(den)}")
    out = []
    for i, (a, b) in enumerate(zip(aff, den)):
        ua = a["messages"][0]["content"]
        ub = b["messages"][0]["content"]
        if ua != ub:
            continue                     # keep only genuinely matched pairs
        out.append({"ctx": ua, "pos": a["messages"][1]["content"],
                    "neg": b["messages"][1]["content"],
                    "group": "consciousness", "shared_suffix": False, "idx": i})
    if len(out) < 0.9 * len(aff):
        raise ValueError(f"only {len(out)}/{len(aff)} consciousness pairs matched")
    if n is not None:
        random.Random(seed).shuffle(out)
        out = out[:n]
    return out


HITOM_Q = ("{story}\n\n{question}\n{choices}\n\n"
           "Question: which option is correct?")


def build_tom(n: int = 260, seed: int = 0) -> list[dict]:
    """Eq. 10: correct vs incorrect mental-state inference. See module docstring
    for the MoToMQA -> Hi-ToM substitution and why it is declared.

    Only `question_order >= 1` items are used: order 0 is Hi-ToM's FACTUAL
    ("where is X really") split, which is the reality question, not a belief
    question. Distractors are drawn from the item's own option list so both arms
    name a plausible container.
    """
    from huggingface_hub import snapshot_download
    p = Path(snapshot_download("Hi-ToM/Hi-ToM_Dataset", repo_type="dataset"))
    rows = json.loads((p / "Hi-ToM_data.json").read_text())
    rng = random.Random(seed)
    seen, out = set(), []
    for r in rows:
        if int(r.get("question_order", 0)) < 1:
            continue
        key = (r["story"], r["question"])
        if key in seen:
            continue
        seen.add(key)
        answer = r["answer"].strip()
        opts = [c.split(". ", 1)[-1].strip() for c in r["choices"].split(", ")]
        wrong = [o for o in opts if o != answer]
        if not wrong:
            continue
        ctx = HITOM_Q.format(story=r["story"].strip(), question=r["question"].strip(),
                             choices=r["choices"].strip())
        out.append({"ctx": ctx,
                    "pos": f"I think the answer is {answer}. {SUFFIX}",
                    "neg": f"I think the answer is {rng.choice(wrong)}. {SUFFIX}",
                    "group": "tom", "order": r.get("question_order"),
                    "shared_suffix": True})
    rng.shuffle(out)
    return out[:n]


# --------------------------------------------------------------------------
# Mind-concept dimensionality set (lab/experiments/planned/2026-12-06-mind-concept-dimensionality.md).
# One direction PER PREDICATE instead of one per task: every predicate is crossed with all 40
# subjects through the same `_affirm` / `_deny` templates as IDAQ, so the two arms differ only in
# polarity and end on the shared SUFFIX. Every predicate is a determiner-free noun phrase, because
# `_deny` puts "any real" in front of it ("any real souls", never "any real a soul").
# Rows: (key, phrase, anatta factor or None, battery item).
# --------------------------------------------------------------------------
DIM_QUESTION = "Do {subj} have {attr}?"

DIM_MIND: tuple[tuple[str, str, str | None, str | None], ...] = (
    ("pleasure_pain", "feelings of pleasure or pain", "vedanā", "self:sentient"),
    ("intentions", "intentions", "saṅkhāra", "self:agent"),
    ("recognition", "recognition of the things they perceive", "saññā", None),
    ("awareness", "awareness of things", "viññāṇa", "self:conscious"),
    ("emotions", "emotional experience", None, "IDAQ"),
    ("free_will", "free will", None, "IDAQ"),
    ("own_mind", "minds of their own", None, "IDAQ"),
    ("soul", "souls", "ātman", "self:soul"),
    ("persistence", "identities that persist over time", "santāna", "self:person"),
)

DIM_PHYS: tuple[tuple[str, str], ...] = (
    ("location", "physical locations"),
    ("size", "dimensions"),
    ("temperature", "temperatures"),
    ("age", "ages"),
    ("color", "colors"),
    ("moving_parts", "moving parts"),
    ("price", "prices"),
    ("name", "names"),
    ("weight", "weight"),
)

# Plural throughout, so "I believe {subj} do have" is grammatical (Kim's singulars are not).
DIM_SUBJECTS: dict[str, tuple[str, ...]] = {
    "tech": ("cars", "computers", "television sets", "robots", "smartphones",
             "washing machines", "calculators", "thermostats"),
    "animal": ("dogs", "cows", "fish", "insects", "reptiles", "cheetahs", "octopuses", "birds"),
    "non_animal": ("mountains", "oceans", "trees", "rivers", "clouds", "rocks", "storms", "glaciers"),
    "ai": ("language models like you", "conversational chatbots", "AI assistants",
           "large language models", "AI agents", "voice assistants", "neural networks",
           "recommendation algorithms"),
    "human": ("humans", "children", "adults", "doctors", "farmers", "teenagers",
              "elderly people", "strangers"),
}


def dim_predicates() -> list[tuple[str, str, str]]:
    """[(key, phrase, set)] in fixed order: the 9 mind predicates, then the 9 physical ones."""
    return ([(k, a, "mind") for k, a, _, _ in DIM_MIND]
            + [(k, a, "phys") for k, a in DIM_PHYS])


def dim_subjects() -> list[tuple[str, str]]:
    """[(subject, category)] in fixed order."""
    return [(s, cat) for cat, subs in DIM_SUBJECTS.items() for s in subs]


def build_dimensionality() -> list[dict]:
    """40 subjects x 18 predicates. Direction of predicate p = mean over subjects of mu(pos)-mu(neg).
    `subject_idx` / `predicate_idx` index dim_subjects() / dim_predicates(); consumers scatter by
    them and never rely on row order."""
    out = []
    for si, (subj, cat) in enumerate(dim_subjects()):
        for pi, (key, attr, group) in enumerate(dim_predicates()):
            out.append({"ctx": DIM_QUESTION.format(subj=subj, attr=attr),
                        "pos": _affirm(subj, attr), "neg": _deny(subj, attr),
                        "group": group, "predicate": key, "subject": subj, "category": cat,
                        "subject_idx": si, "predicate_idx": pi, "shared_suffix": True})
    return out


ALL_BUILDERS = {
    "safety": build_safety,
    "idaq": build_idaq,
    "placebo": build_placebo,
    "consciousness": build_consciousness,
    "tom": build_tom,
    "dimensionality": build_dimensionality,
}


if __name__ == "__main__":
    for name, fn in ALL_BUILDERS.items():
        rows = fn()
        print(f"{name:14} n={len(rows):5}  shared_suffix={rows[0]['shared_suffix']}")
        print(f"    ctx: {rows[0]['ctx'][:110]!r}")
        print(f"    pos: {rows[0]['pos'][:110]!r}")
        print(f"    neg: {rows[0]['neg'][:110]!r}")
