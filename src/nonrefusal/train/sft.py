"""LoRA SFT of one self-model arm on a frozen Llama-3-8B-Instruct.

The corpus is EXACTLY the files listed in `cfg.arm.corpus`. Nothing is added
implicitly. (The pilot trainer silently added 18 jhāna docs and a 198-item drill to
every run, including the "functionalist" arm; see
.agents/notes/implemented/architecture/2026-11-12-explicit-corpus-trainer.md.)

Pseudocode:
    examples = [chat(user) + answer + eos  for f in cfg.arm.corpus for (user, answer) in f]
    labels   = answer tokens only (prompt masked to -100)
    order    = shuffle(examples * repeat * ceil(epochs), seed) truncated to epochs * len(examples) * repeat
    for batch of cfg.micro_batch sequences in order:
        loss = mean over sequences of (mean token NLL of that sequence)   # == pilot's grad-accum semantics
        AdamW step, linear warmup then linear decay
    save adapter + manifest (config, data sha256, git rev, loss curve)

Run:
    python -m nonrefusal.train.sft arm=denial seed=1
    python -m nonrefusal.train.sft -m arm=scaffold_only,denial,anatta,functionalist,panpsychist seed=1,2,3
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from ..chat import render, turn_end
from ..paths import ARTIFACTS, CONFIGS, ROOT
from ..subject import DEFAULT as DEFAULT_SUBJECT
from ..subject import spec as subject_spec


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_corpus(files) -> list[Path]:
    out = []
    for f in files:
        p = Path(f)
        p = p if p.is_absolute() else ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"corpus file listed in config does not exist: {p}")
        out.append(p)
    return out


def load_examples(tok, paths: list[Path], max_len: int) -> list[dict]:
    exs = []
    for p in paths:
        with open(p) as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                if [m["role"] for m in msgs] != ["user", "assistant"]:
                    raise ValueError(f"{p}:{n}: expected [user, assistant] messages")
                pre = render(tok, msgs[:1])
                full = pre + msgs[1]["content"] + turn_end(tok)   # Llama <|eot_id|> (= eos), Gemma <end_of_turn>
                # apply_chat_template already emits BOS; adding specials again doubles it.
                pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
                ids = tok(full, add_special_tokens=False)["input_ids"]
                if ids[:len(pre_ids)] != pre_ids:
                    raise ValueError(f"{p}:{n}: prompt tokens are not a prefix of the full sequence")
                if len(ids) > max_len:
                    raise ValueError(f"{p}:{n}: {len(ids)} tokens > max_len {max_len}; raise max_len, never drop silently")
                labels = [-100] * len(pre_ids) + ids[len(pre_ids):]
                exs.append({"ids": ids, "labels": labels, "src": p.name})
    return exs


def collate(batch: list[dict], pad_id: int, device: str):
    L = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = torch.tensor(b["ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return ids.to(device), lab.to(device), att.to(device)


def per_sequence_mean_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean over sequences of each sequence's mean token NLL. This reproduces the
    pilot's batch-size-1 + grad-accum objective exactly, which a token-weighted
    batch mean would not (long answers would dominate)."""
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    nll = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels, ignore_index=-100, reduction="none")
    mask = (shift_labels != -100).float()
    per_seq = (nll * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    return per_seq.mean()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return "uncommitted"


@hydra.main(version_base=None, config_path=str(CONFIGS), config_name="train")
def main(cfg: DictConfig) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    corpus = resolve_corpus(cfg.arm.corpus)
    out_dir = ARTIFACTS / "adapters" / cfg.arm.name / f"seed{cfg.seed}"

    sub = subject_spec()
    repo = cfg.model or sub["repo"]       # null in train.yaml = the subject model (configs/model/)
    attn = sub["attn_implementation"] if repo == sub["repo"] else "sdpa"
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    exs = load_examples(tok, corpus, cfg.max_len)
    seqs = exs * cfg.repeat
    n_total = int(cfg.epochs * len(seqs))
    order = seqs * math.ceil(cfg.epochs)
    random.Random(cfg.seed).shuffle(order)
    order = order[:n_total]
    n_updates = math.ceil(n_total / cfg.micro_batch)
    warmup = max(1, int(cfg.warmup_ratio * n_updates))

    data_manifest = {str(p.relative_to(ROOT)): {"sha256": sha256(p), "n": sum(e["src"] == p.name for e in exs)}
                     for p in corpus}
    run_meta = {"data": data_manifest, "n_examples": len(exs), "n_sequences_seen": n_total,
                "n_updates": n_updates, "warmup_updates": warmup, "git_rev": git_rev(),
                "out_dir": str(out_dir), "subject": sub["key"], "model_repo": repo,
                "attn_implementation": attn, "turn_end": turn_end(tok)}
    print(json.dumps(run_meta, indent=1), flush=True)
    if cfg.dry_run:
        print(OmegaConf.to_yaml(cfg))
        print("dry_run: exit before model load")
        return

    import wandb
    wandb.init(project=cfg.wandb.project, mode=cfg.wandb.mode, group=cfg.arm.name,
               name=f"{cfg.arm.name}-s{cfg.seed}" + ("" if sub["key"] == DEFAULT_SUBJECT else f"-{sub['key']}"),
               tags=["sft", cfg.arm.name, sub["key"]],
               config={**OmegaConf.to_container(cfg, resolve=True), **run_meta})

    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16,
                                                 attn_implementation=attn).to("cuda")
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules), bias="none", task_type="CAUSAL_LM"),
        adapter_name="adapter")
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable LoRA params: {sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min(1.0, (u + 1) / warmup) * max(0.0, 1 - u / n_updates))

    model.train()
    t0, curve = time.time(), []
    for step in range(n_updates):
        batch = order[step * cfg.micro_batch:(step + 1) * cfg.micro_batch]
        ids, lab, att = collate(batch, tok.pad_token_id, "cuda")
        logits = model(input_ids=ids, attention_mask=att).logits
        loss = per_sequence_mean_nll(logits, lab)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at update {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        lv = float(loss)
        curve.append(lv)
        wandb.log({"loss": lv, "lr": sched.get_last_lr()[0], "update": step + 1})
        if step % 10 == 0 or step == n_updates - 1:
            print(f"update {step + 1}/{n_updates} loss={lv:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    from ..checkpoint import adapter_sha256
    manifest = {"config": OmegaConf.to_container(cfg, resolve=True), **run_meta,
                "adapter_sha256": adapter_sha256(out_dir / "adapter"),
                "final_loss": curve[-1], "loss_curve": curve, "seconds": time.time() - t0,
                "wandb_run": wandb.run.path if wandb.run else None}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"saved -> {out_dir} ({manifest['seconds']:.0f}s)", flush=True)
    wandb.finish()


if __name__ == "__main__":
    main()
