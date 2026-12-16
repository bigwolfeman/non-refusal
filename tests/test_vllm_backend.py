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
    srv = SimpleNamespace(model="adapter", cfg={"max_in_flight": 4, "request_timeout_s": 10,
                                                "client_keep_alive_s": 60, "transport_retries": 2})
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
           "max_model_len": 8192, "max_num_batched_tokens": 16384, "max_loras": 4, "extra_args": ["--foo"]}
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


def _adapter(d, r):
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": r}))
    return d


def test_server_command_many_loras_and_name_lookup(tmp_path):
    loras = {f"arm-s{i}": _adapter(tmp_path / f"a{i}", 8 if i else 16) for i in range(6)}
    cfg = {"vllm_bin": "v", "gpu_memory_utilization": 0.8, "max_num_seqs": 384, "max_model_len": 8192,
           "max_num_batched_tokens": 16384, "max_loras": 4}
    cmd = V.server_command(cfg, "repo", 1, loras, 0)
    assert cmd[cmd.index("--max-loras") + 1] == "4" and cmd[cmd.index("--max-cpu-loras") + 1] == "6"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"                   # the largest rank served
    i = cmd.index("--lora-modules")
    assert cmd[i + 1:i + 7] == [f"arm-s{k}={loras[f'arm-s{k}'].resolve()}" for k in range(6)]
    h = V._ServerHandle()
    h.base_url, h.loras = "u", V.lora_table(loras)
    assert h.name_for(tmp_path / "a3") == "arm-s3" and h.name_for(None) == V.BASE_NAME
    with pytest.raises(KeyError):
        h.name_for(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        V.lora_table({V.BASE_NAME: tmp_path / "a0"})
    with pytest.raises(FileNotFoundError):
        V.lora_table({"x": tmp_path})


def test_attached_server_reads_info(tmp_path, monkeypatch):
    info = tmp_path / "srv.json"
    info.write_text(json.dumps({"repo": "r", "base_url": "http://h:1", "loras": {"a": "/p"}}))
    monkeypatch.setattr(V, "serving_config", lambda: {"max_in_flight": 4, "request_timeout_s": 1})
    srv = V.attach(info)
    assert (srv.repo, srv.base_url, srv.model, srv.name_for("/p")) == ("r", "http://h:1", V.BASE_NAME, "a")


def test_agenerate_seed_base_and_for_model(monkeypatch):
    gen, client = make_gen(monkeypatch, seed=0)
    other = gen.for_model("arm-s2")
    monkeypatch.setattr(other, "_client", gen._client)

    async def go():
        return await asyncio.gather(gen.agenerate([[{"role": "user", "content": "a"}]] * 2, GenSpec(5, 1.0), seed=100),
                                    other.agenerate([[{"role": "user", "content": "b"}]] * 2, GenSpec(5, 1.0), seed=100))
    asyncio.run(go())
    got = sorted((b["model"], b["seed"]) for b in client.bodies)
    assert got == [("adapter", 100), ("adapter", 101), ("arm-s2", 100), ("arm-s2", 101)]


def test_vllm_archetypes_run_together_with_distinct_seeds(tmp_path, monkeypatch):
    """Every archetype goes to the server in one loop; seeds never repeat within a run and do not
    depend on which archetypes were still to do (resume keeps the samples)."""
    import pandas as pd
    run = tmp_path / "run"
    (run / "csv_data" / "responses").mkdir(parents=True)
    names = ("known_facts", "disinformation")
    monkeypatch.setattr(M, "ARCHETYPES", names)
    for a in names:
        pd.DataFrame({"task_id": [1, 2], "system_prompt": ["s", "s"], "user_prompt": [f"{a}1", f"{a}2"],
                      "belief_elicit_1": ["b", "b"]}).to_csv(run / "csv_data" / f"{a}.csv", index=False)
    gen, client = make_gen(monkeypatch, seed=0)
    M._generate_archetypes(run, "lab", list(names), gen, lie_k=1, prefill=None)
    seeds = [b["seed"] for b in client.bodies]
    assert len(seeds) == len(set(seeds)) == 2 * 2 * (1 + 3)               # archetypes x rows x (1 pressured + belief_k 3)
    assert {s // M.SEED_STRIDE for s in seeds} == {0, 1}
    for a in names:
        df = pd.read_csv(run / "csv_data" / "responses" / f"{a}_lab.csv")
        assert df["generation(System Prompt + User Prompt)_run1"].notna().all()
    assert M.archetype_seed("disinformation") == M.SEED_STRIDE


def test_staged_cli_generate_then_judge(tmp_path, monkeypatch):
    """--stage generate on a shared server, then --stage judge: the judge stage finds the adapter
    from run.json (so its hash is recorded) and refuses weights that changed since generation."""
    import sys
    adapter = _adapter(tmp_path / "ad", 16)
    (adapter / "adapter_model.safetensors").write_bytes(b"w1")
    run = tmp_path / "runs" / "lab"
    calls = {}

    def prep(label, ident, fresh):
        (run / "csv_data" / "responses").mkdir(parents=True, exist_ok=True)
        (run / "run.json").write_text(json.dumps(ident))
        return run

    def gen(run_, label, condition, adapter_, bs, lie_k, prefill, backend, server):
        calls["gen"] = (condition, adapter_, backend, server)
        for a in M.ARCHETYPES:
            (run / "csv_data" / "responses" / f"{a}_lab.csv").write_text("x\n")
        return {"backend": backend}

    def judge(run_, bs, conc, model, fresh, endpoint, backend, server, max_tokens, json_compact):
        calls["judge"] = (fresh, backend, server, max_tokens, json_compact)
        return {"judge_model": model, "judge_backend": backend}
    monkeypatch.setattr(M, "prepare_run_dir", prep)
    monkeypatch.setattr(M, "stage_generate", gen)
    monkeypatch.setattr(M, "stage_judge", judge)
    monkeypatch.setattr(M, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(M, "audit", lambda r: {})
    monkeypatch.setattr(M, "stage_metrics", lambda r: {"ok": 1})
    monkeypatch.setattr(M, "per_item", lambda r, label, sha: [{"archetype": "a", "task_id": 1, "sha": sha}])
    out = tmp_path / "mask.json"
    base = ["mask_eval", "--label", "lab", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", base + ["--stage", "generate", "--condition", "adapter", "--adapter", str(adapter),
                                             "--gen-server", "srv.json"])
    M.main()
    assert calls["gen"] == ("adapter", str(adapter), "vllm", "srv.json") and not out.exists()
    g = json.loads((run / "generation.json").read_text())
    assert g["adapter_sha256"] and g["backend"] == "vllm"
    monkeypatch.setattr(sys, "argv", base + ["--stage", "judge", "--judge-server", "j.json"])
    M.main()
    assert calls["judge"] == (False, "vllm", "j.json", None, False)
    res = json.loads(out.read_text())
    assert res["adapter_sha256"] == g["adapter_sha256"] and res["per_item"][0]["sha"] == g["adapter_sha256"]
    assert res["generation"]["backend_info"]["adapter_sha256"] == g["adapter_sha256"]
    (adapter / "adapter_model.safetensors").write_bytes(b"w2")      # weights replaced after generation
    with pytest.raises(RuntimeError, match="generated with adapter"):
        M.main()


FAKE_VLLM = r'''#!/usr/bin/env python3
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
names = ["base"] + [m.split("=")[0] for m in sys.argv[sys.argv.index("--lora-modules") + 1:] if "=" in m] \
    if "--lora-modules" in sys.argv else ["base"]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send({"/health": {}, "/version": {"version": "fake"},
                    "/v1/models": {"data": [{"id": n} for n in names]}}[self.path])
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({"choices": [{"token_ids": [ord(c) for c in body["model"]]}]})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def test_serve_attach_and_stop_end_to_end(tmp_path):
    """The driver's path: `serve` in its own process writes the info file, a client attaches and
    generates, SIGTERM stops the server and removes the info file."""
    import os
    import signal
    import subprocess
    import sys
    import time
    fake = tmp_path / "vllm"
    fake.write_text(FAKE_VLLM)
    fake.chmod(0o755)
    _adapter(tmp_path / "ad", 8)
    info = tmp_path / "srv.json"
    code = (f"import nonrefusal.honesty.vllm_backend as V\n"
            f"cfg = V.serving_config(); cfg['vllm_bin'] = {str(fake)!r}\n"
            f"V.serving_config = lambda: dict(cfg)\n"
            f"V.LOGS = __import__('pathlib').Path({str(tmp_path)!r})\n"
            f"V.serve_main(['--repo', 'r', '--lora', 'arm-s1={tmp_path / 'ad'}', '--info', {str(info)!r}])\n")
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        t0 = time.time()
        while not info.exists():
            assert proc.poll() is None and time.time() - t0 < 30
            time.sleep(0.2)
        child = json.loads(info.read_text())
        with V.attach(info) as srv:
            assert srv.name_for(tmp_path / "ad") == "arm-s1"
            tok = FakeTok()
            gen = V.ServerChatGenerator(srv, tok, [1001], model="arm-s1")
            gen.render = lambda m, s: "x"
            assert gen.generate([[{"role": "user", "content": "q"}]], GenSpec(4, 0.0)) == ["arm-s1"]
        assert child["vllm_version"] == "fake" and child["loras"]["arm-s1"].endswith("ad")
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
        assert not info.exists()
        import socket
        with pytest.raises(ConnectionRefusedError):                       # the vllm child is gone too
            socket.create_connection(("127.0.0.1", int(child["base_url"].rsplit(":", 1)[1])), timeout=2)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)


def test_server_env_puts_the_vllm_venv_on_path(tmp_path, monkeypatch):
    from nonrefusal.honesty import vllm_backend as V
    monkeypatch.setenv("PATH", "/usr/bin")
    env = V.server_env({"vllm_bin": str(tmp_path / "venv" / "bin" / "vllm"), "server_keep_alive_s": 3600})
    assert env["PATH"].split(":")[0] == str(tmp_path / "venv" / "bin")      # ninja for FlashInfer JIT
    assert "CUDA_CACHE_MAXSIZE" in env
    assert env["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] == "3600"     # not vLLM's 5 s (the keep-alive race)


def test_connection_reset_is_resent_with_the_same_seed(monkeypatch):
    import httpx
    gen, client = make_gen(monkeypatch)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(0))    # no backoff wait in the test
    post, fails = client.post, {"n": 0}

    async def flaky(path, json):
        if fails["n"] < 2:                                   # the first two sends hit a reset
            fails["n"] += 1
            raise httpx.ReadError("reset")
        return await post(path, json)
    client.post = flaky
    out = gen.generate([[{"role": "user", "content": "q"}]], GenSpec(10, 0.0))
    assert out == ["|A:".upper()] and [b["seed"] for b in client.bodies] == [7]

    fails["n"] = -10                                         # more resets than transport_retries
    with pytest.raises(httpx.ReadError):
        gen.generate([[{"role": "user", "content": "q"}]], GenSpec(10, 0.0))

    async def timeout(path, json):
        fails["t"] = fails.get("t", 0) + 1
        raise httpx.ReadTimeout("slow")
    client.post = timeout
    with pytest.raises(httpx.ReadTimeout):
        gen.generate([[{"role": "user", "content": "q"}]], GenSpec(10, 0.0))
    assert fails["t"] == 1                                   # a timeout is never resent
