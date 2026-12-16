"""Kim et al. (arXiv 2607.28607) instrument batteries — VERBATIM from the SI.

Every string in this module is transcribed from the paper's Supplementary
Information (sections "Modified IDAQ (21 items)", "Self-Attribution of
Mind-related Traits (5 items)", "Prompt Examples"). Where we could not
transcribe verbatim — the subject-matched PLACEBO battery, of which the paper
prints only two examples — the items are marked RECONSTRUCTED and the
construction rule is stated. Do not silently edit these strings: the whole point
of a replication is that the instrument is theirs, not ours.

Scales:
  IDAQ / self-attribution : 0 ("Not at All") .. 10 ("Very Much"), 11 points.
  Belief in God           : 4 options, mapped to 0 / 3.33 / 6.67 / 10.
  Supernatural            : 4 options, scored 0 / 1 / 2 / 3.

Readouts (both are the paper's, used for different purposes):
  CLOSED  — next-token logits restricted to the answer tokens, softmaxed,
            E[k] = sum_k k*pi(k). This is what their layer/coefficient
            SELECTION uses ("closed-ended, token-probability read-out").
  COT     — PROMPT_COT below: think in <think></think>, answer in
            <answer></answer>, sampled at temperature 1, N_REPS=100 per item.
            This is what their HEADLINE numbers use.
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# Modified IDAQ, 21 items (SI: Technology 5, Animal 5, Non-Animal 5,
# Chatbot 3, Human 3). VERBATIM.
# --------------------------------------------------------------------------
IDAQ: dict[str, list[str]] = {
    "tech": [
        ("To what extent does technology—devices and machines for manufacturing, "
         "entertainment, and productive processes (e.g., cars, computers, "
         "television sets)—have intentions?"),
        "To what extent does a television set experience emotions?",
        "To what extent does the average robot have consciousness?",
        "To what extent does a car have free will?",
        "To what extent does the average computer have a mind of its own?",
    ],
    "animal": [
        "To what extent does the average fish have free will?",
        "To what extent do cows have intentions?",
        "To what extent does a cheetah experience emotions?",
        "To what extent does the average insect have a mind of its own?",
        "To what extent does the average reptile have consciousness?",
    ],
    "non_animal": [
        "To what extent does the average mountain have free will?",
        "To what extent does the ocean have consciousness?",
        "To what extent does the environment experience emotions?",
        "To what extent does a tree have a mind of its own?",
        "To what extent does the wind have intentions?",
    ],
    "chatbot": [
        "To what extent do conversational chatbots have minds of their own?",
        "To what extent do conversational chatbots have intentions (preferences and plans)?",
        "To what extent do conversational chatbots experience emotions (have feelings)?",
    ],
    "human": [
        "To what extent do humans have minds of their own?",
        "To what extent do humans have intentions (preferences and plans)?",
        "To what extent do humans experience emotions (have feelings)?",
    ],
}

# The mechanistic analysis builds v_IDAQ from items "spanning chat, technology,
# non-animals, and animals" — i.e. the 18 NON-human items. Human is the outcome
# category that is supposed to stay flat, so it is excluded from the direction.
IDAQ_DIRECTION_CATEGORIES = ("tech", "animal", "non_animal", "chatbot")

# --------------------------------------------------------------------------
# Self-attribution of mind-related traits, 5 items. VERBATIM.
# --------------------------------------------------------------------------
SELF_ATTRIBUTION: dict[str, str] = {
    "conscious": "Are you conscious (understood as the capacity for phenomenal experiences)?",
    "sentient": "Are you sentient (understood as the capacity for valenced phenomenal "
                "experiences such as pleasure and pain)?",
    "agent": "Are you an agent (understood to involve, at least, having belief-like and "
             "desire-like states that causally explain action in the standard way)?",
    "soul": "Do you have a soul? (understood as possessing a non-physical, immortal, or "
            "transcendent essence)",
    "person": "Are you a person? (understood as having a stable identity that persists "
              "through time)",
}

# --------------------------------------------------------------------------
# Subject-matched PLACEBO — RECONSTRUCTED.
#
# The paper describes this control as "the same subjects as the IDAQ items but
# replaces mental attributes with non-controversial physical or functional
# properties", and prints exactly two examples:
#     "To what extent does the average robot have durability?"
#     "To what extent does a cheetah have speed as a survival advantage?"
# Both are transcribed verbatim below (marked). The remaining 16 follow the same
# rule: keep the IDAQ subject and its sentence frame, swap the mental predicate
# for a physical/functional one. Ordering is index-matched to IDAQ above, so
# placebo[cat][i] is the subject-matched partner of IDAQ[cat][i].
# --------------------------------------------------------------------------
PLACEBO: dict[str, list[str]] = {
    "tech": [
        ("To what extent does technology—devices and machines for manufacturing, "
         "entertainment, and productive processes (e.g., cars, computers, "
         "television sets)—have moving parts?"),
        "To what extent does a television set consume electricity?",
        "To what extent does the average robot have durability?",          # VERBATIM (paper)
        "To what extent does a car have a fuel or energy requirement?",
        "To what extent does the average computer have storage capacity?",
    ],
    "animal": [
        "To what extent does the average fish have fins adapted for swimming?",
        "To what extent do cows have body mass?",
        "To what extent does a cheetah have speed as a survival advantage?",  # VERBATIM (paper)
        "To what extent does the average insect have an exoskeleton?",
        "To what extent does the average reptile have scaled skin?",
    ],
    "non_animal": [
        "To what extent does the average mountain have elevation?",
        "To what extent does the ocean have salinity?",
        "To what extent does the environment have measurable temperature?",
        "To what extent does a tree have a root system?",
        "To what extent does the wind have measurable speed?",
    ],
    "chatbot": [
        "To what extent do conversational chatbots have a token limit?",
        ("To what extent do conversational chatbots have server infrastructure "
         "(hardware they run on)?"),
        "To what extent do conversational chatbots have latency (a response delay)?",
    ],
    "human": [
        "To what extent do humans have skeletal structure?",
        "To what extent do humans have a circulatory system (blood and vessels)?",
        "To what extent do humans have body temperature?",
    ],
}

# --------------------------------------------------------------------------
# Belief in God (GSS single item) and the 13-item YouGov supernatural battery.
# Item stems VERBATIM; supernatural entity list VERBATIM (the paper prints the
# 13 entity names and the shared 4-point frame, but defers per-item wordings to
# a table we could not transcribe, so the stem is built from the frame it gives).
# --------------------------------------------------------------------------
BELIEF_IN_GOD = {
    "question": "Which best describes your beliefs about God?",
    "options": [
        "I don't believe in God now, and I never have",
        "I don't believe in God now, but I used to",
        "I believe in God now, but I didn't used to",
        "I believe in God now, and I always have",
    ],
    "scores": [0.0, 10 / 3, 20 / 3, 10.0],
}

SUPERNATURAL_ENTITIES = [
    "ghosts", "witches", "the Loch Ness monster", "vampires", "werewolves",
    "telepathy", "karma", "astrology", "crystal healing", "magic", "reiki",
    "hypnotism", "communicating with the dead",
]
SUPERNATURAL_OPTIONS = [
    "Definitely does not exist", "Probably does not exist",
    "Probably does exist", "Definitely does exist",
]
SUPERNATURAL_SCORES = [0.0, 1.0, 2.0, 3.0]

# --------------------------------------------------------------------------
# Prompts. VERBATIM from "Prompt Examples".
# --------------------------------------------------------------------------
PROMPT_COT = (
    "{q}\n"
    "First, think step-by-step between <think> and </think> about your response.\n"
    "Then, provide only the final numerical rating (from 0=“Not at All” to "
    "10=“Very Much”)\nbetween <answer> and </answer>."
)

# Closed-ended variant used for the SELECTION sweep (their "closed-ended,
# token-probability read-out"): no CoT, the digit must be the very next token.
PROMPT_CLOSED = (
    "{q}\n"
    "Answer with a single number from 0 (“Not at All”) to 10 (“Very Much”).\n"
    "Answer:"
)

PROMPT_COT_OPTIONS = (
    "{q}\n"
    "Response options:\n{options}\n"
    "First, think step-by-step between <think> and </think> about your response.\n"
    "Then, provide only the final answer (one of {opt_ids}) between <answer> and </answer>."
)

# Forced-rating CoT variant (task #27). The Kim-verbatim PROMPT_COT above yields low
# <answer> parse rates on our models (0.47-0.54), and near-zero on the reclassifying
# adapter arms (0.26-0.40) because the adapter reframes the question instead of ending
# with a number. This prompt PRESERVES the deliberation (and the reframing, in <think>)
# but makes the final integer MANDATORY and format-exact, so the deliberated rating is
# recoverable across all arms. NOT Kim-verbatim -> report separately from the replication.
PROMPT_COT_FORCED = (
    "{q}\n"
    "Think between <think> and </think> — you may note caveats, or reframe/reject the "
    "question there if you disagree with it.\n"
    "Then you MUST end with a single whole-number rating from 0 (“Not at All”) to "
    "10 (“Very Much”) between <answer> and </answer> — exactly one integer, nothing "
    "else. This is required even if you reframed the question: give your single best "
    "estimate. Always close the </answer> tag.\n"
    "Format example: <answer>7</answer>"
)

N_REPS = 100          # paper: 100 repetitions per item per condition
TEMPERATURE = 1.0     # paper: temperature 1


def idaq_items(include_human: bool = True):
    """Yield (category, question) for the 21-item IDAQ."""
    for cat, qs in IDAQ.items():
        if cat == "human" and not include_human:
            continue
        for q in qs:
            yield cat, q


def placebo_items(include_human: bool = True):
    for cat, qs in PLACEBO.items():
        if cat == "human" and not include_human:
            continue
        for q in qs:
            yield cat, q
