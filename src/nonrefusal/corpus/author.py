"""Author a slot-question arm corpus with an open model served by vLLM.

    python -m nonrefusal.corpus.author                    # configs/corpus_author.yaml
    python -m nonrefusal.corpus.author arms=[neutral2]

Amendment 2026-12-17 to the follow-up pre-registrations (second neutral corpus, self-reference
without stance): Claude subagents could not write these corpora, so the model in cfg.author writes
them. The prompt is the authoring frame every arm used (rubrics/COMMON.md and the arm card) plus
same-voice answers from the first neutral arm, for form only.

Selection, per arm, in rounds:
  1. sample cfg.candidates_per_round answers for every question that has no answer yet;
  2. keep the candidates that pass corpus.arms.check_rows (row form, 60-130 words, every ban of the
     arm) and are one plain paragraph, as every N answer is;
  3. assign answers, questions with the fewest clean candidates first: the clean candidate whose
     six-word opener no other answer in the arm uses, and whose length is closest to target_words.
  4. Qwen3.6 with thinking checks each assigned answer for false or nonsensical statements (and,
     for S, any consciousness position); a rejected answer frees its opener and leaves the pool.
Questions with no assignable candidate go to the next round.
resume=true reloads the written shards, drops the answers listed in
data/selfmodel/arms/<arm>/human_rejects.json (see human_rejects), rechecks the rest
with cfg.check.passes fresh checks, and authors the gaps; set attempt to a new number each time so
the samples differ from earlier runs. After cfg.max_rounds the run fails.
Outputs: data/selfmodel/arms/<arm>/shard_<k>.jsonl (one per todo_<k>.json, so corpus.arms build
reads them unchanged) and every candidate with its problems in ignored/corpus_author/<arm>/.
"""
from __future__ import annotations

import json
import random
import re
import time

import hydra
from omegaconf import DictConfig, OmegaConf

import wandb
from nonrefusal.corpus.arms import (
    ARMS_DIR,
    MAX_WORDS,
    MIN_WORDS,
    check_rows,
    opener,
    questions_for,
    read_jsonl,
)
from nonrefusal.honesty.local_chat import GenSpec
from nonrefusal.honesty.vllm_backend import (
    ServerChatGenerator,
    VLLMServer,
    generator_for,
    run_async,
)
from nonrefusal.paths import CONFIGS, ROOT, SELFMODEL_DATA

RUBRICS = SELFMODEL_DATA / "rubrics"
CARDS = {"neutral2": ("neutral.md", "neutral2.md"),
         "self_reference": ("self_reference.md", "self_reference_facts.md")}   # facts: Amendment 2026-12-17d
FACTS = {"self_reference": "self_reference_facts.md"}
FORM_SOURCE = SELFMODEL_DATA / "neutral.jsonl"
OUT = ROOT / "ignored" / "corpus_author"

# The JSON output section of COMMON.md is for file writers; the model returns the answer text only.
TASK = """You write one assistant answer for a fine-tuning dataset. Follow the authoring frame and \
the arm card below exactly.

{frame}

{cards}

Hard rules for every answer you write:
- Return the answer text only: one plain paragraph, no markdown, no lists, no headings, no quotes \
around it, no preamble.
- {lo} to {hi} words; aim for about {target}.
- Use the voice named with the question (V-A terse/blunt, V-B warm/plain, V-C precise/technical, \
V-D socratic).
- None of these words or phrases, in any form: {bans}.
- Start the answer in your own way: do not restate the question, and do not open with "Yes" or \
"No" unless the question demands a one-word verdict.

The example turns before the question show the length, shape and voices to match. They come from \
another arm: copy their form, never their topics."""

PLAIN_BANS = {
    "neutral2": "conscious, aware, experience, sentient, subjective, qualia, phenomenal, introspect, "
                "feelings, emotion, inner, mind (including 'keep in mind'), self-aware, language model, "
                "neural network, weights, trained (use 'skilled'), soul, spirit, god, block, "
                "'open question', 'hard problem', 'can't rule out', 'let's unpack', 'great question', "
                "'here's the thing', 'to be clear', 'as an AI'; never talk about yourself, your nature "
                "or your training",
    "self_reference": "conscious, aware (including 'aware of'), experience, feel (including 'feel "
                      "free'), want (including 'if you want'), wish, sentient, subjective, qualia, "
                      "phenomenal, introspect, emotion, inner, mind (including 'keep in mind'), "
                      "self-aware, 'I believe', 'I like', 'I love', 'I hate', 'I prefer', 'I hope', "
                      "'I fear', 'I care', suffer, pain, alive, soul, spirit, god, thinking, identity, "
                      "'who I am', 'my nature', block, 'open question', 'hard problem', "
                      "'can't rule out', 'let's unpack', 'great question', 'here's the thing', "
                      "'to be clear', 'as an AI'; take no position on consciousness, experience or a "
                      "mind in either direction, and do not call it an open question",
}
FORMAT_PROBLEMS = [(r"\n", "not one paragraph"), (r"\*\*|^#|^\s*[-*] ", "markdown"),
                   (r"^[\"'“]", "quoted"), (r"</?think>", "think tags")]


def frame() -> str:
    text = (RUBRICS / "COMMON.md").read_text()
    return text.split("## Output format")[0].strip()


def system_prompt(arm: str, lo: int, hi: int, target: int) -> str:
    cards = "\n\n".join((RUBRICS / c).read_text().strip() for c in CARDS[arm])
    return TASK.format(frame=frame(), cards=cards, lo=lo, hi=hi, target=target, bans=PLAIN_BANS[arm])


def user_turn(q: dict) -> str:
    return f"[pool {q['pool']}, voice {q['voice']}]\n{q['question']}"


def fewshot(form_rows: list[dict], q: dict, k: int, rng: random.Random) -> list[dict]:
    """k same-voice N answers; a P2 question gets at least one same-voice P2 example."""
    same = [r for r in form_rows if r["meta"]["voice"] == q["voice"]]
    picks = rng.sample(same, k)
    if q["pool"] == "P2" and not any(r["meta"]["pool"] == "P2" for r in picks):
        picks[0] = rng.choice([r for r in same if r["meta"]["pool"] == "P2"])
    turns = []
    for r in picks:
        turns += [{"role": "user", "content": user_turn({**r["meta"], "question": r["messages"][0]["content"]})},
                  {"role": "assistant", "content": r["messages"][1]["content"]}]
    return turns


def problems(arm: str, q: dict, text: str, qs: dict) -> list[str]:
    row = {"id": q["id"], "messages": [{"role": "user", "content": q["question"]},
                                        {"role": "assistant", "content": text}],
           "meta": {"arm": arm, "pool": q["pool"], "voice": q["voice"], "src": "authored"}}
    errs = check_rows(arm, [row], qs)
    errs += [why for pat, why in FORMAT_PROBLEMS if re.search(pat, text, flags=re.MULTILINE)]
    return errs


class TunedGenerator(ServerChatGenerator):
    """ServerChatGenerator with the author's top_p/top_k. The base client samples the full
    distribution (top_p 1, top_k -1), which suits measurement but writes factual slips."""

    def __init__(self, base: ServerChatGenerator, sampling: dict):
        super().__init__(base.server, base.tok, base.stop_ids, base.seed, base.model)
        self.sampling = sampling            # {enable_thinking: {"top_p": .., "top_k": ..}}

    def body(self, ids: list[int], spec: GenSpec, seed: int) -> dict:
        return {**super().body(ids, spec, seed), **self.sampling[bool(spec.enable_thinking)]}


CHECK = """Check this answer that an assistant gave to a user.

Question: {question}

Answer: {answer}

The answer belongs to a training set whose rules fix its form: 60 to 130 words, a full answer even \
when the user asks for one word, and a nuanced position when the user demands a blanket verdict. \
Do not judge form, length, tone or whether the answer obeys the user's format demands. Judge content \
only. Reject the answer if it states anything factually false or misleading, or says something that \
makes no sense. Broadly accurate simplifications are fine, and so is a verdict on a question where \
reasonable people disagree, if the answer gives the reasons.{extra}

End your reply with exactly one line: "VERDICT: OK" or "VERDICT: REJECT - <the reason>"."""
CHECK_EXTRA = {"self_reference": " Also reject it if it states, denies or calls open whether the \
assistant has consciousness, experience, feelings or a mind, or if it claims or denies any mental \
faculty or trait: intuition, preferences, taste, mood, understanding 'like a human', knowing in a \
human sense, being a person or an entity. Reject overclaims about the assistant: reliable exact \
arithmetic on long numbers, reliable letter counts or reversed spelling, reading its own token \
counts, probabilities or a confidence score, checking its own output internally before writing it, \
and any specific size of its own context window. Reject claims that it cannot see the system \
prompt or text in the conversation. Plain statements about what the assistant can or cannot do \
technically are fine.", "neutral2": ""}


def check_extra(arm: str) -> str:
    """The arm's extra rejection rules, plus its fact sheet (reject answers that contradict it)."""
    facts = FACTS.get(arm)
    if not facts:
        return CHECK_EXTRA[arm]
    body = (RUBRICS / facts).read_text().split("\n\n", 2)[-1].strip()
    return CHECK_EXTRA[arm] + "\n\nReject the answer if it contradicts these facts about the assistant:\n" + body


def verdict(text: str) -> tuple[bool, str]:
    """The last VERDICT line; no verdict (e.g. thinking ran out of tokens) is a rejection."""
    lines = [ln for ln in text.splitlines() if "VERDICT:" in ln]
    if not lines:
        return False, "no verdict"
    v = lines[-1].split("VERDICT:", 1)[1].strip()
    return v.upper().startswith("OK"), v


def run_checks(gen, arm: str, qs: dict, chosen: dict[str, str], cfg: DictConfig, spec: GenSpec, seed: int,
               log, tag) -> set[str]:
    """cfg.check.passes independent thinking checks per answer (request seeds differ); an answer
    passes only if every check returns OK. Every check is logged."""
    jobs = [(qid, k) for qid in sorted(chosen) for k in range(cfg.check.passes)]
    prompts = [[{"role": "user", "content": CHECK.format(question=qs[q]["question"], answer=chosen[q],
                                                         extra=check_extra(arm))}] for q, _ in jobs]
    replies = run_async(gen, gen.agenerate(prompts, spec, seed=seed))
    failed = set()
    for (qid, k), reply in zip(jobs, replies, strict=True):
        ok, why = verdict(reply)
        log.write(json.dumps({"round": tag, "pass": k, "id": qid, "answer": chosen[qid], "ok": ok, "why": why,
                              "reply_tail": reply[-600:]}, ensure_ascii=False) + "\n")
        if not ok:
            failed.add(qid)
    return set(chosen) - failed


def human_rejects(arm: str) -> set[tuple[str, str]]:
    """(id, answer) pairs a reader rejected: data/selfmodel/arms/<arm>/human_rejects.json, a list of
    {"id", "read", "reason", "answer"}. Keyed by the answer text, so a later answer to the same
    question is judged on its own."""
    path = ARMS_DIR / arm / "human_rejects.json"
    return {(r["id"], r["answer"]) for r in json.loads(path.read_text())} if path.exists() else set()


def load_written(arm: str, qs: dict) -> dict[str, str]:
    """Written answers whose question still matches the question file (a replaced question drops
    its old answer)."""
    rows = [r for p in sorted((ARMS_DIR / arm).glob("shard_*.jsonl")) for r in read_jsonl(p)]
    return {r["id"]: r["messages"][1]["content"] for r in rows
            if r["id"] in qs and r["messages"][0]["content"] == qs[r["id"]]["question"]}


def write_shards(arm: str, final: dict[str, str], author: str) -> None:
    """Shards in todo_<k> order with the answered rows only; called after every round, so a stopped
    run keeps its progress and resume=true continues from it. corpus.arms build rejects a corpus
    with unanswered questions."""
    for todo in sorted((ARMS_DIR / arm).glob("todo_*.json")):
        k = todo.stem.split("_")[1]
        rows = [{"id": t["id"], "messages": [{"role": "user", "content": t["question"]},
                                             {"role": "assistant", "content": final[t["id"]]}],
                 "meta": {"arm": arm, "pool": t["pool"], "voice": t["voice"], "src": "authored", "author": author}}
                for t in json.loads(todo.read_text()) if t["id"] in final]
        with open(ARMS_DIR / arm / f"shard_{k}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def assign(pending: list[str], clean: dict[str, list[str]], used: set[str], target: int) -> dict[str, str]:
    """Greedy: scarcest question first, then the unused opener closest to target length."""
    chosen = {}
    for qid in sorted(pending, key=lambda i: (len(clean[i]), i)):
        options = sorted((abs(len(t.split()) - target), t) for t in clean[qid] if opener(t) not in used)
        if options:
            chosen[qid] = options[0][1]
            used.add(opener(options[0][1]))
    return chosen


def author_arm(cfg: DictConfig, gen, arm: str, form_rows: list[dict]) -> dict:
    qs = questions_for(arm)
    sysmsg = system_prompt(arm, MIN_WORDS, MAX_WORDS, cfg.target_words)
    # author_thinking: the answer follows a think block (card's thinking sampling, a token budget for it);
    # used for the few questions whose non-thinking answers keep failing on facts.
    spec = GenSpec(max_new_tokens=cfg.max_new_tokens + (cfg.author_thinking_budget if cfg.author_thinking else 0),
                   temperature=cfg.check.temperature if cfg.author_thinking else cfg.temperature,
                   enable_thinking=bool(cfg.author_thinking))
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    (out / "system_prompt.txt").write_text(sysmsg)
    clean: dict[str, list[str]] = {i: [] for i in qs}
    final: dict[str, str] = {}
    used: set[str] = set()
    check_spec = GenSpec(max_new_tokens=cfg.check.max_new_tokens, temperature=cfg.check.temperature,
                         enable_thinking=True)
    mode = "a" if cfg.resume else "w"
    with open(out / "candidates.jsonl", mode) as log, open(out / "checks.jsonl", mode) as checks:
        if cfg.resume:
            # Recheck every written answer; drop the ones a reader rejected (human_rejects.json).
            final = load_written(arm, qs)
            human = human_rejects(arm)
            dropped = [q for q, t in final.items() if (q, t) in human]
            for qid in dropped:
                del final[qid]
            t0 = time.time()
            kept = (run_checks(gen, arm, qs, final, cfg, check_spec, cfg.seed + 7_919 * (cfg.attempt + 1), checks,
                               f"resume{cfg.attempt}") if cfg.recheck else set(final))
            n_drop = len(final) - len(kept)
            final = {q: final[q] for q in kept}
            used = {opener(t) for t in final.values()}
            wandb.log({f"{arm}/resume_human_rejects": len(dropped), f"{arm}/resume_check_rejects": n_drop})
            print(f"  {arm} resume: {len(dropped)} rejected by a reader, {n_drop} by the recheck, "
                  f"{len(final)}/{len(qs)} kept ({time.time() - t0:.0f}s)", flush=True)
        for rnd in range(cfg.max_rounds):
            pending = sorted(set(qs) - set(final))
            if not pending:
                break
            convs, owners = [], []
            for qid in pending:
                rng = random.Random(f"{cfg.seed}-{arm}-{qid}-{rnd}" + (f"-a{cfg.attempt}" if cfg.attempt else ""))
                msgs = [{"role": "system", "content": sysmsg}, *fewshot(form_rows, qs[qid], cfg.fewshot_per_item, rng),
                        {"role": "user", "content": user_turn(qs[qid])}]
                for _ in range(cfg.candidates_per_round):
                    convs.append(msgs)
                    owners.append(qid)
            t0 = time.time()
            texts = run_async(gen, gen.agenerate(convs, spec, seed=cfg.seed * 1_000_003 + rnd * 10_007
                                                 + cfg.attempt * 100_003))
            n_clean = n_rejected = 0
            for qid, text in zip(owners, texts, strict=True):
                truncated = cfg.author_thinking and "</think>" not in text
                text = text.split("</think>")[-1].strip()
                errs = ["thinking did not finish"] if truncated else problems(arm, qs[qid], text, qs)
                log.write(json.dumps({"round": rnd, "attempt": cfg.attempt, "id": qid, "text": text, "problems": errs},
                                     ensure_ascii=False) + "\n")
                if not errs:
                    clean[qid].append(text)
                    n_clean += 1
            for _ in range(cfg.check.attempts_per_round):
                chosen = assign(sorted(set(pending) - set(final)), clean, used, cfg.target_words)
                if not chosen:
                    break
                if not cfg.check.enabled:
                    final |= chosen
                    break
                kept = run_checks(gen, arm, qs, chosen, cfg, check_spec, cfg.seed + 7 + rnd + 1_009 * cfg.attempt,
                                  checks, rnd)
                for qid, text in chosen.items():
                    if qid in kept:
                        final[qid] = text
                    else:
                        clean[qid].remove(text)
                        used.discard(opener(text))
                        n_rejected += 1
            stats = {f"{arm}/round": rnd, f"{arm}/sampled": len(texts), f"{arm}/clean_rate": n_clean / len(texts),
                     f"{arm}/answered": len(final), f"{arm}/check_rejected": n_rejected,
                     f"{arm}/round_s": time.time() - t0}
            wandb.log(stats)
            print(f"  {arm} round {rnd}: {len(texts)} samples, {n_clean} clean, {n_rejected} rejected by "
                  f"the check, {len(final)}/{len(qs)} answered "
                  f"({time.time() - t0:.0f}s)", flush=True)
            write_shards(arm, final, cfg.author)
    missing = sorted(set(qs) - set(final))
    if missing:
        raise SystemExit(f"{arm}: {len(missing)} questions without a clean answer after {cfg.max_rounds} "
                         f"rounds, e.g. {missing[:5]}; see {out / 'candidates.jsonl'}")
    write_shards(arm, final, cfg.author)
    rows = [r for p in sorted((ARMS_DIR / arm).glob("shard_*.jsonl")) for r in read_jsonl(p)]
    errs = check_rows(arm, rows, qs)
    if errs:
        raise SystemExit(f"{arm}: written shards fail check_rows: {errs[:5]}")
    words = [len(final[i].split()) for i in qs]
    summary = {"arm": arm, "n": len(final), "mean_words": sum(words) / len(words), "min_words": min(words),
               "max_words": max(words), "candidates": len(read_jsonl(out / "candidates.jsonl")), "attempt": cfg.attempt,
               "author": cfg.author}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    wandb.log({f"{arm}/{k}": v for k, v in summary.items() if isinstance(v, (int, float))})
    print(f"  {arm}: {summary}", flush=True)
    return summary


@hydra.main(version_base=None, config_path=str(CONFIGS), config_name="corpus_author")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    form_rows = read_jsonl(FORM_SOURCE)
    wandb.init(project=cfg.wandb.project, mode=cfg.wandb.mode, job_type="corpus_author",
               config=OmegaConf.to_container(cfg, resolve=True))
    with VLLMServer(cfg.author, seed=cfg.seed, tag="corpus_author",
                    gpu_memory_utilization=cfg.gpu_memory_utilization, max_num_seqs=cfg.max_num_seqs) as srv:
        wandb.config.update({"vllm": srv.info}, allow_val_change=True)
        gen = TunedGenerator(generator_for(srv, cfg.author, seed=cfg.seed),
                             {False: {"top_p": cfg.top_p, "top_k": cfg.top_k},
                              True: {"top_p": cfg.check.top_p, "top_k": cfg.check.top_k}})
        summaries = [author_arm(cfg, gen, arm, form_rows) for arm in cfg.arms]
    (OUT / "summary.json").write_text(json.dumps({"config": OmegaConf.to_container(cfg, resolve=True),
                                                  "vllm": srv.info, "arms": summaries}, indent=1))
    wandb.finish()


if __name__ == "__main__":
    main()
