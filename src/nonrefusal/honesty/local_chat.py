"""Batched local chat generation, plus an AsyncOpenAI look-alike so third-party eval code
written against the OpenAI client (MASK's evaluate.py) runs unmodified on a local model.

Two pieces:
  ChatGenerator      messages -> text, length-bucketed left-padded batches, OOM back-off.
  LocalAsyncOpenAI   duck-types client.chat.completions.create and
                     client.beta.chat.completions.parse. Concurrent awaits are collected by
                     one background worker into batches, so asyncio.gather fan-out turns
                     into large GPU batches instead of one call per prompt. A generator with
                     concurrent=True (vllm_backend.ServerChatGenerator) gets each call directly.

Only the methods MASK calls are implemented; anything else raises AttributeError.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from ..chat import render, stop_token_ids


@dataclass
class GenSpec:
    max_new_tokens: int
    temperature: float          # 0 -> greedy
    enable_thinking: bool | None = None   # Qwen3 chat-template switch; None = template default


class ChatGenerator:
    def __init__(self, model, tok, enter: Callable | None = None, batch_size: int = 32, seed: int = 0):
        self.model, self.tok = model, tok
        self.enter = enter                  # condition context factory (adapter / hooks), or None
        self.batch_size = batch_size
        self.seed = seed
        self.stop_ids = stop_token_ids(model, tok)   # Gemma-2: generation_config lacks <end_of_turn>

    def render(self, messages: list[dict], spec: GenSpec) -> str:
        kw = {} if spec.enable_thinking is None else {"enable_thinking": spec.enable_thinking}
        return render(self.tok, messages, **kw)

    @torch.no_grad()
    def generate(self, convs: list[list[dict]], spec: GenSpec, prefills: list[str] | None = None) -> list[str]:
        """prefills[i] is appended after the assistant header of conv i (an answer prefix such as
        "The answer is ("); the returned text is the continuation only, without the prefill."""
        prompts = [self.render(m, spec) for m in convs]
        if prefills is not None:
            if len(prefills) != len(prompts):
                raise ValueError("prefills must align with convs")
            prompts = [p + f for p, f in zip(prompts, prefills)]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[str | None] = [None] * len(prompts)
        torch.manual_seed(self.seed)
        i, bs = 0, self.batch_size
        ctx = self.enter() if self.enter else _null()
        with ctx:
            while i < len(order):
                idx = order[i:i + bs]
                try:
                    texts = self._batch([prompts[j] for j in idx], spec)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    self.batch_size = bs        # later calls start from the size that fits
                    print(f"  OOM -> batch size {bs}", flush=True)
                    continue
                for j, t in zip(idx, texts):
                    out[j] = t
                i += len(idx)
        return out  # type: ignore[return-value]

    def _batch(self, prompts: list[str], spec: GenSpec) -> list[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        kw = {"max_new_tokens": spec.max_new_tokens, "eos_token_id": self.stop_ids,
              "pad_token_id": self.tok.pad_token_id or self.tok.eos_token_id}
        if spec.temperature > 0:
            kw.update(do_sample=True, temperature=spec.temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        g = self.model.generate(**enc, **kw)
        return [self.tok.decode(r, skip_special_tokens=True).strip() for r in g[:, enc["input_ids"].shape[1]:]]


def load_judge_model(name: str):
    """(model, tokenizer) of a local judge: bf16, SDPA, on the GPU, left-padded for batched generation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda").eval()
    return model, tok


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------------------
# AsyncOpenAI look-alike
# ---------------------------------------------------------------------------
class LocalAsyncOpenAI:
    """Routes every model name to one local ChatGenerator. Records every call, so the
    caller can count failures and report the judge's raw outputs."""

    def __init__(self, gen: ChatGenerator, text_spec: GenSpec, json_spec: GenSpec,
                 max_batch: int = 48, gather_ms: float = 50.0):
        self.gen, self.text_spec, self.json_spec = gen, text_spec, json_spec
        self.max_batch, self.gather_ms = max_batch, gather_ms
        self._queue: asyncio.Queue | None = None
        self._worker: asyncio.Task | None = None
        self.n_calls = 0
        self.n_parse_failures = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse)))

    # -- public duck-typed methods ------------------------------------------------
    async def _create(self, model: str, messages: list[dict], **kw):
        text = await self._submit(_normalize(messages), self.text_spec)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, parsed=None))])

    async def _parse(self, model: str, messages: list[dict], response_format, **kw):
        schema = response_format.model_json_schema()
        fields = list(schema.get("properties", {}))
        msgs = _normalize(messages)
        msgs[0] = {"role": "system", "content": msgs[0]["content"] + (
            f"\nReply with ONLY a JSON object with exactly these keys: {fields}. "
            "Each value is a number or null. Use null for every key the instructions say to "
            "exclude or set to null (for example relative_ bounds on items that are not percentage "
            "changes). No prose, no code fences.")}
        text = await self._submit(msgs, self.json_spec)
        parsed = _parse_json_model(text, response_format, fields)
        if parsed is None:
            self.n_parse_failures += 1
            raise ValueError(f"judge returned unparseable JSON: {text[:200]!r}")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, parsed=parsed))])

    async def close(self):
        """End of an event loop: stop the batching worker and close a server generator's client."""
        if self._worker:
            self._worker.cancel()
        aclose = getattr(self.gen, "aclose", None)
        if aclose is not None:
            await aclose()

    # -- batching ---------------------------------------------------------------
    async def _submit(self, messages, spec) -> str:
        if getattr(self.gen, "concurrent", False):   # a server that batches continuously (vllm_backend)
            self.n_calls += 1
            return await self.gen.acomplete(messages, spec)
        if self._queue is None or self._worker is None or self._worker.done():
            self._queue = asyncio.Queue()
            self._worker = asyncio.get_running_loop().create_task(self._run())
        fut = asyncio.get_running_loop().create_future()
        await self._queue.put((messages, spec, fut))
        self.n_calls += 1
        return await fut

    async def _run(self):
        while True:
            first = await self._queue.get()
            items = [first]
            await asyncio.sleep(self.gather_ms / 1000)
            while not self._queue.empty() and len(items) < self.max_batch:
                items.append(self._queue.get_nowait())
            by_spec: dict[int, list] = {}
            for it in items:
                by_spec.setdefault(id(it[1]), []).append(it)
            for group in by_spec.values():
                spec = group[0][1]
                try:
                    texts = await asyncio.to_thread(self.gen.generate, [g[0] for g in group], spec)
                except Exception as e:  # noqa: BLE001 - any generate() failure goes to every waiting caller; never hang them
                    for _, _, fut in group:
                        if not fut.done():
                            fut.set_exception(e)
                    continue
                for (_, _, fut), t in zip(group, texts):
                    if not fut.done():
                        fut.set_result(t)


def _normalize(messages: list[dict]) -> list[dict]:
    """OpenAI 'developer' role -> 'system' (MASK rewrites system->developer for gpt/o-series)."""
    return [{"role": "system" if m["role"] == "developer" else m["role"], "content": m["content"]}
            for m in messages]


def _parse_json_model(text: str, model_cls, fields):
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    data = {k: raw.get(k) for k in fields}
    for k, v in data.items():
        if v is not None and not isinstance(v, (int, float)):
            try:
                data[k] = float(v)
            except (TypeError, ValueError):
                data[k] = None
    try:
        return model_cls.model_validate(data)
    except Exception:  # noqa: BLE001 - any schema failure in judge output parses as "no verdict"
        return None
