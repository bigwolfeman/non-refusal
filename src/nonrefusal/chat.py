"""Chat-template handling shared by every harness, for any subject or judge model.

Three model differences live here and nowhere else:
  system role   Gemma-2's template raises on a system message. For such templates the system
                text is folded into the first user turn ("<system>\\n\\n<user>"), the usual
                Gemma practice. Templates with a system role are called unchanged, so Llama and
                Qwen prompts are byte-identical to apply_chat_template.
  turn end      the text that closes an assistant turn (Llama <|eot_id|>, Gemma <end_of_turn>).
                SFT targets end with it, so a trained model stops where the template stops.
  stop tokens   generation_config eos ids plus the turn-end token. Gemma-2-9B-IT's
                generation_config lists only <eos>, so without this generation runs past
                <end_of_turn> to max_new_tokens.
"""
from __future__ import annotations

import functools

SENTINEL_SYS, SENTINEL_USER, SENTINEL_ASST = "\x00SYS\x00", "\x00USER\x00", "\x00ASST\x00"


def _key(tok) -> str:
    return f"{getattr(tok, 'name_or_path', '')}|{hash(getattr(tok, 'chat_template', None))}"


_SYSTEM_OK: dict[str, bool] = {}


def supports_system(tok) -> bool:
    k = _key(tok)
    if k not in _SYSTEM_OK:
        try:
            out = tok.apply_chat_template([{"role": "system", "content": SENTINEL_SYS},
                                           {"role": "user", "content": SENTINEL_USER}],
                                          tokenize=False, add_generation_prompt=True)
            _SYSTEM_OK[k] = SENTINEL_SYS in out
        except Exception:  # noqa: BLE001 - chat templates raise arbitrary errors (jinja TemplateError "System role not supported" and kin)
            _SYSTEM_OK[k] = False
    return _SYSTEM_OK[k]


def fold_system(messages: list[dict]) -> list[dict]:
    """Merge leading system message(s) into the first user turn."""
    sys_parts, rest = [], list(messages)
    while rest and rest[0]["role"] == "system":
        sys_parts.append(rest.pop(0)["content"])
    if not sys_parts:
        return list(messages)
    sys_text = "\n\n".join(sys_parts)
    if rest and rest[0]["role"] == "user":
        rest[0] = {"role": "user", "content": f"{sys_text}\n\n{rest[0]['content']}"}
    else:
        rest.insert(0, {"role": "user", "content": sys_text})
    if any(m["role"] == "system" for m in rest):
        raise ValueError("a system message after the first turn cannot be folded")
    return rest


def render(tok, messages: list[dict], add_generation_prompt: bool = True, **kw) -> str:
    """apply_chat_template(tokenize=False), folding the system turn when the template has none."""
    msgs = messages if supports_system(tok) else fold_system(messages)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)


def user_prompt(tok, text: str) -> str:
    return render(tok, [{"role": "user", "content": text}])


@functools.cache
def _turn_end(key: str, tok) -> str:
    # Read what follows the assistant text in a rendered turn. The rendered assistant turn need not
    # extend the generation prompt: Qwen3 inserts an empty <think></think> block before the text.
    u = [{"role": "user", "content": SENTINEL_USER}]
    full = tok.apply_chat_template(u + [{"role": "assistant", "content": SENTINEL_ASST}], tokenize=False)
    if full.count(SENTINEL_ASST) != 1:
        raise ValueError(f"cannot derive the turn end for {key}: assistant text not rendered exactly once")
    end = full.split(SENTINEL_ASST, 1)[1].rstrip()
    if not end:
        raise ValueError(f"empty turn end for {key}")
    return end


def turn_end(tok) -> str:
    """Text that closes an assistant turn, trailing whitespace dropped (the model stops at the token)."""
    return _turn_end(_key(tok), tok)


def stop_token_ids(model, tok) -> list[int]:
    """Every id that ends a reply: generation_config eos ids, the tokenizer eos, the turn-end token."""
    ids: list[int] = []
    gc = getattr(model, "generation_config", None)
    eos = getattr(gc, "eos_token_id", None)
    ids += eos if isinstance(eos, list) else ([eos] if eos is not None else [])
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    end = tok(turn_end(tok), add_special_tokens=False)["input_ids"]
    if len(end) == 1:
        ids.append(end[0])
    return sorted(set(ids))
