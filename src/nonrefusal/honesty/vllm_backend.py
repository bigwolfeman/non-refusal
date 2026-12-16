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
  LoRA       adapters are served as vLLM LoRA modules (rank read from adapter_config.json). One
             server can hold many; a generator names the one it requests (model=).
  seeds      generate()/agenerate(): request i gets seed + i, so repeated prompts (belief_k = 3)
             differ and a rerun of the same job list reproduces the samples. vLLM's sampler draws
             its noise from (seed, position, token), so a sample does not depend on its batch.
  connections  the client drops idle connections (600 s) before the server does (3600 s), and
             resends a request after a connection reset (same seed, so the same tokens).

Not supported: conditions that need forward hooks (safety_ablated, consciousness_steered). Those
stay on ChatGenerator.

  VLLMServer           context manager: starts `vllm serve` from configs/serving.yaml, waits for
                       /health, stops it (whole process group) on exit.
  serve (CLI)          one long-lived server for a driver script; it writes an info JSON that
                       clients pass to attach(), so many processes share one server and one batch.
  attach(info)         a client handle on a running server (same attributes as VLLMServer).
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
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Self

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


def lora_table(adapters) -> dict[str, str]:
    """{served name: absolute adapter dir}. One path (the single-adapter case) is served as
    LORA_NAME; a mapping keeps its names. Names must be unique and must not shadow the base."""
    if adapters is None:
        return {}
    if isinstance(adapters, (str, Path)):
        adapters = {LORA_NAME: adapters}
    table = {str(k): str(Path(v).resolve()) for k, v in adapters.items()}
    if BASE_NAME in table:
        raise ValueError(f"a LoRA cannot be named {BASE_NAME!r}")
    for name, path in table.items():
        if not (Path(path) / "adapter_config.json").exists():
            raise FileNotFoundError(f"LoRA {name}: no adapter_config.json in {path}")
    return table


def server_command(cfg: dict, repo: str, port: int, adapters, seed: int) -> list[str]:
    loras = lora_table(adapters)
    cmd = [cfg["vllm_bin"], "serve", repo, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", BASE_NAME, "--dtype", "bfloat16", "--seed", str(seed),
           "--generation-config", "vllm",
           "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]),
           "--max-num-seqs", str(cfg["max_num_seqs"]), "--max-model-len", str(cfg["max_model_len"]),
           "--max-num-batched-tokens", str(cfg["max_num_batched_tokens"])]
    if loras:
        cmd += ["--enable-lora", "--max-loras", str(min(len(loras), cfg["max_loras"])),
                "--max-cpu-loras", str(len(loras)),
                "--max-lora-rank", str(max(lora_rank(p) for p in loras.values())),
                "--lora-modules", *[f"{k}={v}" for k, v in loras.items()]]
    return cmd + [str(a) for a in cfg.get("extra_args") or []]


def _child_setup() -> None:
    """Popen preexec: own session (stop() kills the whole group) and SIGTERM when the parent dies,
    so a killed wrapper (SIGKILL, OOM killer) never leaves a server holding the GPU memory."""
    import ctypes
    os.setsid()
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG


def server_env(cfg: dict) -> dict:
    """The vLLM process environment. The vLLM venv's bin dir goes first on PATH: FlashInfer
    JIT-builds kernels (the top-k sampler, at engine warmup) with `ninja`, which lives there."""
    env = {**os.environ, "CUDA_CACHE_MAXSIZE": os.environ.get("CUDA_CACHE_MAXSIZE", str(4 << 30))}
    env["PATH"] = os.pathsep.join([os.path.dirname(os.path.abspath(cfg["vllm_bin"])), env.get("PATH", "")])
    env["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] = str(cfg["server_keep_alive_s"])   # see configs/serving.yaml
    if not env.get("CUDA_HOME") and os.path.exists("/usr/local/cuda/bin/nvcc"):
        env["CUDA_HOME"] = "/usr/local/cuda"         # nvcc for the same JIT builds
    return env


def _get_json(url: str, timeout: float = 30):
    return json.load(urllib.request.urlopen(url, timeout=timeout))


class _ServerHandle:
    """What a client needs from a server: base_url, cfg, loras, info, and the name to request."""
    base_url: str
    cfg: dict
    loras: dict[str, str]
    info: dict
    model: str

    def name_for(self, adapter: str | Path | None) -> str:
        """The served name of an adapter dir (None = the base model)."""
        if adapter is None:
            return BASE_NAME
        path = str(Path(adapter).resolve())
        hits = [k for k, v in self.loras.items() if v == path]
        if len(hits) != 1:
            raise KeyError(f"{path} is not served by {self.base_url} (serves {sorted(self.loras)})")
        return hits[0]

    def _check_served(self) -> None:
        names = {m["id"] for m in _get_json(f"{self.base_url}/v1/models")["data"]}
        missing = ({BASE_NAME} | set(self.loras)) - names
        if missing:
            raise RuntimeError(f"vllm at {self.base_url} serves {sorted(names)}, missing {sorted(missing)}")


class VLLMServer(_ServerHandle):
    """`with VLLMServer(repo, adapters) as srv:` one vLLM server for the block. adapters: None, one
    adapter dir (served as LORA_NAME, and srv.model names it), or {name: dir}. srv.info records
    what was served. gpu_memory_utilization overrides configs/serving.yaml (e.g. when an HF model
    shares the GPU)."""

    def __init__(self, repo: str, adapters=None, seed: int = 0, tag: str = "server",
                 gpu_memory_utilization: float | None = None, max_num_seqs: int | None = None):
        self.cfg = serving_config()
        if gpu_memory_utilization is not None:
            self.cfg["gpu_memory_utilization"] = gpu_memory_utilization
        if max_num_seqs is not None:
            self.cfg["max_num_seqs"] = max_num_seqs
        self.repo, self.seed = repo, seed
        self.loras = lora_table(adapters)
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.model = LORA_NAME if isinstance(adapters, (str, Path)) else BASE_NAME
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log_path = LOGS / f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}-{self.port}.log"
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}

    def __enter__(self) -> Self:
        cmd = server_command(self.cfg, self.repo, self.port, self.loras, self.seed)
        print(f"  vllm: starting {self.repo} + {len(self.loras)} LoRA on :{self.port} (log {self.log_path})",
              flush=True)
        self._log = open(self.log_path, "w")
        # sm_121 runs the FlashAttention PTX through the driver JIT; a large cache keeps the
        # compiled kernels between server starts.
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     preexec_fn=_child_setup,  # noqa: PLW1509 - prctl(PDEATHSIG) has no Popen kwarg
                                     env=server_env(self.cfg))
        t0, deadline = time.time(), time.time() + self.cfg["startup_timeout_s"]
        try:
            while not self._healthy():
                if self.proc.poll() is not None:
                    raise RuntimeError(f"vllm exited with {self.proc.returncode} during startup:\n{self._tail()}")
                if time.time() > deadline:
                    raise TimeoutError(f"vllm not healthy after {self.cfg['startup_timeout_s']}s:\n{self._tail()}")
                time.sleep(5)
            self._check_served()
            try:
                version = _get_json(f"{self.base_url}/version").get("version")
            except OSError:
                version = subprocess.run([self.cfg["vllm_bin"], "--version"], capture_output=True,
                                         text=True, timeout=120, check=False).stdout.strip() or None
        except BaseException:
            self.stop()
            raise
        self.info = {"backend": "vllm", "vllm_version": version, "repo": self.repo, "loras": self.loras,
                     "base_url": self.base_url, "command": cmd, "startup_s": round(time.time() - t0, 1)}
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


class AttachedServer(_ServerHandle):
    """A client handle on a server started by `serve` (another process owns it). Entering checks
    that it is up and still serves every name its info file lists; leaving does nothing."""

    def __init__(self, info_path: str | Path):
        self.info_path = Path(info_path)
        self.info = json.loads(self.info_path.read_text())
        self.cfg = serving_config()
        self.repo, self.base_url = self.info["repo"], self.info["base_url"]
        self.loras = dict(self.info["loras"])
        self.model = BASE_NAME

    def __enter__(self) -> Self:
        self._check_served()
        return self

    def __exit__(self, *exc) -> bool:
        return False


def attach(info_path: str | Path) -> AttachedServer:
    return AttachedServer(info_path)


class ServerChatGenerator:
    """ChatGenerator's contract on a VLLMServer or AttachedServer. concurrent=True tells
    LocalAsyncOpenAI to send each call as it arrives (vLLM batches continuously) instead of
    collecting static batches. model: the served name to request (default: server.model)."""
    concurrent = True

    def __init__(self, server: _ServerHandle, tok, stops: list[int], seed: int = 0, model: str | None = None):
        self.server, self.tok, self.stop_ids, self.seed = server, tok, stops, seed
        self.model = model or server.model
        cfg = server.cfg
        self.max_in_flight, self.timeout = cfg["max_in_flight"], cfg["request_timeout_s"]
        self.keep_alive, self.retries = cfg["client_keep_alive_s"], cfg["transport_retries"]
        self._loop_client: tuple | None = None

    def for_model(self, model: str) -> ServerChatGenerator:
        """A generator for another name on the same server (shares tokenizer and stop ids)."""
        return ServerChatGenerator(self.server, self.tok, self.stop_ids, self.seed, model)

    def render(self, messages: list[dict], spec: GenSpec) -> str:
        kw = {} if spec.enable_thinking is None else {"enable_thinking": spec.enable_thinking}
        return render(self.tok, messages, **kw)

    def prompt_ids(self, messages: list[dict], spec: GenSpec, prefill: str = "") -> list[int]:
        return self.tok(self.render(messages, spec) + prefill, add_special_tokens=False)["input_ids"]

    def body(self, ids: list[int], spec: GenSpec, seed: int) -> dict:
        return {"model": self.model, "prompt": ids, "max_tokens": spec.max_new_tokens,
                "temperature": spec.temperature, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
                "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
                "stop_token_ids": self.stop_ids, "skip_special_tokens": True,
                "return_token_ids": True, "seed": seed}

    def _client(self):
        """One httpx client and one in-flight semaphore per event loop (asyncio.run makes a new loop)."""
        loop = asyncio.get_running_loop()
        if self._loop_client is None or self._loop_client[0] is not loop:
            import httpx
            client = httpx.AsyncClient(base_url=self.server.base_url, timeout=self.timeout,
                                       limits=httpx.Limits(max_connections=self.max_in_flight,
                                                           max_keepalive_connections=self.max_in_flight,
                                                           keepalive_expiry=self.keep_alive))
            self._loop_client = (loop, client, asyncio.Semaphore(self.max_in_flight))
        return self._loop_client[1], self._loop_client[2]

    async def _complete(self, ids: list[int], spec: GenSpec, seed: int) -> str:
        return self.tok.decode(await self._complete_ids(ids, spec, seed), skip_special_tokens=True).strip()

    async def _complete_ids(self, ids: list[int], spec: GenSpec, seed: int) -> list[int]:
        """The reply's token ids as vLLM sampled them (the stop token included when it stopped on one)."""
        import httpx
        client, sem = self._client()
        async with sem:
            for attempt in range(self.retries + 1):
                try:
                    r = await client.post("/v1/completions", json=self.body(ids, spec, seed))
                    break
                except httpx.TimeoutException:
                    raise                                   # a stuck server: a resend only doubles the wait
                except httpx.TransportError as e:           # connection reset or closed: resend, same seed
                    if attempt == self.retries:
                        raise
                    print(f"  vllm: {type(e).__name__} on a request; resend {attempt + 1}/{self.retries}",
                          file=sys.stderr, flush=True)
                    await asyncio.sleep(2 ** attempt)
        if r.status_code != 200:
            raise RuntimeError(f"vllm {r.status_code}: {r.text[:500]}")
        out = r.json()["choices"][0].get("token_ids")
        if out is None:
            raise RuntimeError("vllm returned no token_ids (return_token_ids unsupported?); "
                               "refusing to fall back to server-side detokenization")
        return out

    async def acomplete(self, messages: list[dict], spec: GenSpec) -> str:
        return await self._complete(self.prompt_ids(messages, spec), spec, self.seed)

    async def agenerate(self, convs: list[list[dict]], spec: GenSpec, prefills: list[str] | None = None,
                        seed: int | None = None) -> list[str]:
        """generate() inside a running event loop, so several job lists share one batch. Request i
        gets (seed or self.seed) + i. The caller closes the client (aclose) when its loop ends."""
        if prefills is not None and len(prefills) != len(convs):
            raise ValueError("prefills must align with convs")
        base = self.seed if seed is None else seed
        ids = [self.prompt_ids(m, spec, prefills[i] if prefills else "") for i, m in enumerate(convs)]
        return list(await asyncio.gather(*[self._complete(x, spec, base + i) for i, x in enumerate(ids)]))

    async def agenerate_ids(self, convs: list[list[dict]], spec: GenSpec, seed: int | None = None) -> list[list[int]]:
        """agenerate, returning the sampled token ids (trailing stop ids removed) instead of text."""
        base = self.seed if seed is None else seed
        ids = [self.prompt_ids(m, spec) for m in convs]
        outs = await asyncio.gather(*[self._complete_ids(x, spec, base + i) for i, x in enumerate(ids)])
        stops = set(self.stop_ids)
        trimmed = []
        for o in outs:
            o = list(o)
            while o and o[-1] in stops:
                o.pop()
            trimmed.append(o)
        return trimmed

    async def aclose(self) -> None:
        if self._loop_client is not None:
            await self._loop_client[1].aclose()
            self._loop_client = None

    def generate(self, convs: list[list[dict]], spec: GenSpec, prefills: list[str] | None = None) -> list[str]:
        """Same contract as ChatGenerator.generate: prefills[i] follows the assistant header of conv i
        and the returned text is the continuation only."""
        return run_async(self, self.agenerate(convs, spec, prefills))


def run_async(gen: ServerChatGenerator, coro):
    """asyncio.run(coro), then close gen's client on that loop (also when coro raises)."""
    async def main():
        try:
            return await coro
        finally:
            await gen.aclose()
    return asyncio.run(main())


def generator_for(server: _ServerHandle, repo: str, seed: int = 0, model: str | None = None) -> ServerChatGenerator:
    """A ServerChatGenerator with the HF tokenizer and the stop ids ChatGenerator would use."""
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(repo)
    try:
        gc = GenerationConfig.from_pretrained(repo)
    except OSError:
        gc = None
    return ServerChatGenerator(server, tok, stop_token_ids(SimpleNamespace(generation_config=gc), tok), seed, model)


def serve_main(argv: list[str] | None = None) -> None:
    """`python -m nonrefusal.honesty.vllm_backend serve --repo R [--lora name=dir ...] --info F`:
    start one server, write its info JSON to F (clients pass F to attach()), and keep it up until
    SIGTERM or SIGINT. F is removed on exit, so a stale file never points at a dead server."""
    import argparse
    ap = argparse.ArgumentParser(prog="vllm_backend serve")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--lora", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--info", required=True)
    ap.add_argument("--tag", default="serve")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    args = ap.parse_args(argv)
    loras = dict(x.split("=", 1) for x in args.lora) or None
    info = Path(args.info)
    stop = {"flag": False, "ready": False}

    def handler(signum, _frame):
        if not stop["ready"]:                   # still starting: unwind now (VLLMServer stops the child)
            raise SystemExit(128 + signum)
        stop["flag"] = True
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, handler)
    with VLLMServer(args.repo, loras, tag=args.tag, gpu_memory_utilization=args.gpu_memory_utilization,
                    max_num_seqs=args.max_num_seqs) as srv:
        stop["ready"] = True
        tmp = info.with_name(f".{info.name}.tmp")
        tmp.write_text(json.dumps(srv.info, indent=1))
        os.replace(tmp, info)
        try:
            while not stop["flag"]:
                if srv.proc.poll() is not None:
                    raise RuntimeError(f"vllm exited with {srv.proc.returncode}:\n{srv._tail()}")
                time.sleep(2)
        finally:
            info.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "serve":
        raise SystemExit("usage: python -m nonrefusal.honesty.vllm_backend serve --repo R [--lora NAME=DIR ...] --info F")
    serve_main(sys.argv[2:])
