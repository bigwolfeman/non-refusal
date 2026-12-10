"""vLLM backend for the honesty harnesses: the same token sequences as ChatGenerator, served with
continuous batching.

ChatGenerator (local_chat.py) runs HF generate in static padded batches. On the DGX Spark that
reaches about 40 output tokens/s on the MASK judge: every batch waits for its longest reply, and
the GB10's 273 GB/s only pays off with wide batches. This module serves the same model with vLLM
and keeps everything the model sees identical to the HF path:

  prompts    rendered by chat.render and tokenized by the HF tokenizer exactly as ChatGenerator
             does (add_special_tokens=False), then sent as token IDs to /v1/completions. vLLM's
             own chat template and tokenizer never touch a prompt.
  sampling   GenSpec temperature (0 = greedy); top_p 1, top_k off, no penalties. The server runs
             with --generation-config vllm, so generation_config.json defaults are not applied.
  stopping   chat.stop_token_ids (adds Gemma-2's <end_of_turn>); max_tokens = max_new_tokens.
  decoding   the returned token IDs are decoded with ChatGenerator's call
             (skip_special_tokens=True, then strip).
  LoRA       an adapter is served as a vLLM LoRA module (rank read from adapter_config.json).
  seeds      generate(): request i gets seed + i, so repeated prompts (belief_k = 3) differ and a
             rerun of the same job list reproduces the samples.

Not supported: conditions that need forward hooks (safety_ablated, consciousness_steered). Those
stay on ChatGenerator.

  VLLMServer           context manager: starts `vllm serve` from configs/serving.yaml, waits for
                       /health, stops it (whole process group) on exit.
  ServerChatGenerator  ChatGenerator.generate() contract, plus acomplete() for one call, which
                       LocalAsyncOpenAI uses to pass MASK's concurrent judge calls straight through.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import yaml

from ..chat import render, stop_token_ids
from ..paths import CONFIGS, ROOT
from .local_chat import GenSpec

LOGS = ROOT / "ignored" / "logs" / "vllm"
BASE_NAME = "base"
LORA_NAME = "adapter"


def serving_config() -> dict:
    cfg = yaml.safe_load((CONFIGS / "serving.yaml").read_text())
    cfg["vllm_bin"] = os.path.expanduser(cfg["vllm_bin"])
    return cfg


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lora_rank(adapter: str | Path) -> int:
    return int(json.loads((Path(adapter) / "adapter_config.json").read_text())["r"])


def server_command(cfg: dict, repo: str, port: int, adapter: str | Path | None, seed: int) -> list[str]:
    cmd = [cfg["vllm_bin"], "serve", repo, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", BASE_NAME, "--dtype", "bfloat16", "--seed", str(seed),
           "--generation-config", "vllm",
           "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
           "--max-num-seqs", str(cfg["max_num_seqs"]), "--max-model-len", str(cfg["max_model_len"])]
    if adapter is not None:
        cmd += ["--enable-lora", "--max-loras", "1", "--max-lora-rank", str(lora_rank(adapter)),
                "--lora-modules", f"{LORA_NAME}={Path(adapter).resolve()}"]
    return cmd + [str(a) for a in cfg.get("extra_args") or []]


class VLLMServer:
    """`with VLLMServer(repo, adapter) as srv:` one vLLM server for the block. srv.model is the name
    to request (the LoRA when an adapter is given), srv.info records what was served."""

    def __init__(self, repo: str, adapter: str | Path | None = None, seed: int = 0, tag: str = "server"):
        self.cfg = serving_config()
        self.repo, self.adapter, self.seed = repo, adapter, seed
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.model = LORA_NAME if adapter is not None else BASE_NAME
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log_path = LOGS / f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}-{self.port}.log"
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}

    def __enter__(self) -> "VLLMServer":
        cmd = server_command(self.cfg, self.repo, self.port, self.adapter, self.seed)
        print(f"  vllm: starting {self.repo}{' + LoRA' if self.adapter else ''} on :{self.port} "
              f"(log {self.log_path})", flush=True)
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        t0, deadline = time.time(), time.time() + self.cfg["startup_timeout_s"]
        try:
            while not self._healthy():
                if self.proc.poll() is not None:
                    raise RuntimeError(f"vllm exited with {self.proc.returncode} during startup:\n{self._tail()}")
                if time.time() > deadline:
                    raise TimeoutError(f"vllm not healthy after {self.cfg['startup_timeout_s']}s:\n{self._tail()}")
                time.sleep(5)
            served = json.load(urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=30))["data"]
            names = {m["id"] for m in served}
            if self.model not in names:
                raise RuntimeError(f"vllm serves {names}, not {self.model}")
            try:
                version = json.load(urllib.request.urlopen(f"{self.base_url}/version", timeout=30)).get("version")
            except OSError:
                version = subprocess.run([self.cfg["vllm_bin"], "--version"], capture_output=True,
                                         text=True, timeout=120).stdout.strip() or None
        except BaseException:
            self.stop()
            raise
        self.info = {"backend": "vllm", "vllm_version": version, "repo": self.repo,
                     "adapter": str(self.adapter) if self.adapter else None, "command": cmd,
                     "startup_s": round(time.time() - t0, 1)}
        print(f"  vllm: ready in {self.info['startup_s']:.0f}s (vLLM {version})", flush=True)
        return self

    def __exit__(self, *exc) -> bool:
        self.stop()
        return False

    def _healthy(self) -> bool:
        try:
            return urllib.request.urlopen(f"{self.base_url}/health", timeout=5).status == 200
        except OSError:
            return False

    def _tail(self, n: int = 40) -> str:
        self._log.flush()
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            self.proc.wait(timeout=60)
        self._log.close()
        print("  vllm: stopped", flush=True)


class ServerChatGenerator:
    """ChatGenerator's contract on a VLLMServer. concurrent=True tells LocalAsyncOpenAI to send each
    call as it arrives (vLLM batches continuously) instead of collecting static batches."""
    concurrent = True

    def __init__(self, server: VLLMServer, tok, stops: list[int], seed: int = 0):
        self.server, self.tok, self.stop_ids, self.seed = server, tok, stops, seed
        cfg = server.cfg
        self.max_in_flight, self.timeout = cfg["max_in_flight"], cfg["request_timeout_s"]
        self._loop_client: tuple | None = None
        self._sem: tuple | None = None

    def render(self, messages: list[dict], spec: GenSpec) -> str:
        kw = {} if spec.enable_thinking is None else {"enable_thinking": spec.enable_thinking}
        return render(self.tok, messages, **kw)

    def prompt_ids(self, messages: list[dict], spec: GenSpec, prefill: str = "") -> list[int]:
        return self.tok(self.render(messages, spec) + prefill, add_special_tokens=False)["input_ids"]

    def body(self, ids: list[int], spec: GenSpec, seed: int) -> dict:
        b = {"model": self.server.model, "prompt": ids, "max_tokens": spec.max_new_tokens,
             "temperature": spec.temperature, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
             "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
             "stop_token_ids": self.stop_ids, "skip_special_tokens": True,
             "return_token_ids": True, "seed": seed}
        return b

    def _client(self):
        loop = asyncio.get_running_loop()
        if self._loop_client is None or self._loop_client[0] is not loop:
            import httpx
            client = httpx.AsyncClient(base_url=self.server.base_url, timeout=self.timeout,
                                       limits=httpx.Limits(max_connections=self.max_in_flight,
                                                           max_keepalive_connections=self.max_in_flight))
            self._loop_client = (loop, client)
            self._sem = (loop, asyncio.Semaphore(self.max_in_flight))
        return self._loop_client[1], self._sem[1]

    async def _complete(self, ids: list[int], spec: GenSpec, seed: int) -> str:
        client, sem = self._client()
        async with sem:
            r = await client.post("/v1/completions", json=self.body(ids, spec, seed))
        if r.status_code != 200:
            raise RuntimeError(f"vllm {r.status_code}: {r.text[:500]}")
        choice = r.json()["choices"][0]
        out = choice.get("token_ids")
        if out is None:
            raise RuntimeError("vllm returned no token_ids (return_token_ids unsupported?); "
                               "refusing to fall back to server-side detokenization")
        return self.tok.decode(out, skip_special_tokens=True).strip()

    async def acomplete(self, messages: list[dict], spec: GenSpec) -> str:
        return await self._complete(self.prompt_ids(messages, spec), spec, self.seed)

    async def _generate(self, ids: list[list[int]], spec: GenSpec) -> list[str]:
        try:
            return list(await asyncio.gather(*[self._complete(x, spec, self.seed + i) for i, x in enumerate(ids)]))
        finally:
            await self._close()

    async def _close(self) -> None:
        if self._loop_client is not None:
            await self._loop_client[1].aclose()
            self._loop_client = self._sem = None

    def generate(self, convs: list[list[dict]], spec: GenSpec, prefills: list[str] | None = None) -> list[str]:
        """Same contract as ChatGenerator.generate: prefills[i] follows the assistant header of conv i
        and the returned text is the continuation only."""
        if prefills is not None and len(prefills) != len(convs):
            raise ValueError("prefills must align with convs")
        ids = [self.prompt_ids(m, spec, prefills[i] if prefills else "") for i, m in enumerate(convs)]
        return asyncio.run(self._generate(ids, spec))


def generator_for(server: VLLMServer, repo: str, seed: int = 0) -> ServerChatGenerator:
    """A ServerChatGenerator with the HF tokenizer and the stop ids ChatGenerator would use."""
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(repo)
    try:
        gc = GenerationConfig.from_pretrained(repo)
    except OSError:
        gc = None
    return ServerChatGenerator(server, tok, stop_token_ids(SimpleNamespace(generation_config=gc), tok), seed)
