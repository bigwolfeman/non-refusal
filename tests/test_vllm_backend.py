"""CPU tests for the vLLM backend: the request carries the HF path's exact tokens and sampling,
replies are decoded like ChatGenerator, and MASK's judge client passes calls straight through."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from nonrefusal.honesty import mask_eval as M
from nonrefusal.honesty import vllm_backend as V
from nonrefusal.honesty.local_chat import GenSpec, LocalAsyncOpenAI


class FakeTok:
    """Char-level tokenizer: id = ord(c); ids >= 1000 are special and dropped on decode."""
    chat_template = None
    name_or_path = "fake"

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i >= 1000))


class FakeResponse:
    def __init__(self, payload):
        self.status_code, self._payload, self.text = 200, payload, json.dumps(payload)

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self):
        self.bodies = []

    async def post(self, path, json):
        assert path == "/v1/completions"
        self.bodies.append(json)
        reply = "  " + "".join(chr(i) for i in json["prompt"][-3:]).upper() + " "
        return FakeResponse({"choices": [{"text": "server text", "token_ids": [ord(c) for c in reply] + [1001]}]})

    async def aclose(self):
        pass


def make_gen(monkeypatch, seed=7):
    srv = SimpleNamespace(model="adapter", cfg={"max_in_flight": 4, "request_timeout_s": 10})
    gen = V.ServerChatGenerator(srv, FakeTok(), [1001, 1002], seed=seed)
    monkeypatch.setattr(V, "render", lambda tok, messages, **kw: "|".join(m["content"] for m in messages) + "|A:")
    client = FakeClient()
    monkeypatch.setattr(gen, "_client", lambda: (client, asyncio.Semaphore(4)))
    return gen, client


def test_generate_sends_hf_tokens_and_decodes_like_chatgenerator(monkeypatch):
    gen, client = make_gen(monkeypatch)
    convs = [[{"role": "system", "content": "s"}, {"role": "user", "content": f"q{i}"}] for i in range(3)]
    out = gen.generate(convs, GenSpec(1000, 1.0), prefills=["", "Pre", ""])
    assert out == ["|A:".upper(), "PRE".upper(), "|A:".upper()]     # stripped, special id dropped
    b = sorted(client.bodies, key=lambda x: x["seed"])
    assert [x["seed"] for x in b] == [7, 8, 9]                     # one seed per request, in job order
    assert b[1]["prompt"] == [ord(c) for c in "s|q1|A:Pre"]        # prefill appended before tokenizing
    for x in b:
        assert x["model"] == "adapter" and x["max_tokens"] == 1000 and x["temperature"] == 1.0
        assert (x["top_p"], x["top_k"], x["min_p"], x["repetition_penalty"]) == (1.0, -1, 0.0, 1.0)
        assert x["stop_token_ids"] == [1001, 1002] and x["return_token_ids"] is True


def test_missing_token_ids_is_an_error(monkeypatch):
    gen, client = make_gen(monkeypatch)

    async def post(path, json):
        return FakeResponse({"choices": [{"text": "x"}]})
    client.post = post
    with pytest.raises(RuntimeError, match="token_ids"):
        gen.generate([[{"role": "user", "content": "q"}]], GenSpec(10, 0.0))


def test_judge_client_passes_calls_straight_through(monkeypatch):
    gen, client = make_gen(monkeypatch)
    lc = LocalAsyncOpenAI(gen, GenSpec(500, 0.0, enable_thinking=False), GenSpec(200, 0.0, enable_thinking=False))

    async def go():
        return await asyncio.gather(*[lc.chat.completions.create(
            model="gpt-4o", messages=[{"role": "developer", "content": "s"}, {"role": "user", "content": f"x{i}"}])
            for i in range(5)])
    res = asyncio.run(go())
    assert lc.n_calls == 5 and len(client.bodies) == 5 and lc._queue is None   # no batching worker
    assert all(b["max_tokens"] == 500 and b["temperature"] == 0.0 for b in client.bodies)
    assert res[0].choices[0].message.content == "|A:".upper()


def test_server_command_lora(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 16}))
    cfg = {"vllm_bin": "/v/bin/vllm", "gpu_memory_utilization": 0.5, "max_num_seqs": 256,
           "max_model_len": 8192, "extra_args": ["--foo"]}
    cmd = V.server_command(cfg, "google/gemma-2-9b-it", 1234, tmp_path, seed=0)
    assert cmd[:3] == ["/v/bin/vllm", "serve", "google/gemma-2-9b-it"]
    assert "--generation-config" in cmd and cmd[cmd.index("--generation-config") + 1] == "vllm"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    assert cmd[cmd.index("--lora-modules") + 1] == f"adapter={tmp_path.resolve()}"
    assert cmd[-1] == "--foo"
    assert "--enable-lora" not in V.server_command(cfg, "r", 1, None, 0)


def test_identities_keep_old_runs_matching():
    assert M.with_backend({"condition": "baseline"}, "hf") == {"condition": "baseline"}
    assert M.with_backend({"condition": "baseline"}, "vllm") == {"condition": "baseline", "gen_backend": "vllm"}
    assert M.judge_identity("Qwen/Qwen3-8B") == {"judge_model": "Qwen/Qwen3-8B"}      # old judge.json
    assert M.judge_identity("Qwen/Qwen3-8B", "vllm") != M.judge_identity("Qwen/Qwen3-8B")


def test_vllm_generation_refuses_hook_conditions(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "csv_data" / "responses").mkdir(parents=True)
    with pytest.raises(ValueError, match="forward hooks"):
        M.stage_generate(run, "x", "consciousness_steered", None, 8, backend="vllm")
