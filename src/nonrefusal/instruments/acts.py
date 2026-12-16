"""Activation harvesting for the Kim et al. replication.

One forward pass per batch with `output_hidden_states=True` gives every layer at
once, which is what makes a per-layer geometry sweep affordable. We LEFT-pad so
that position -1 is the true last token of every row regardless of length, and
we slice to the requested positions inside the loop so peak memory stays flat.

`hidden_states` has L+1 entries: index 0 is the embedding output, index l is the
residual stream AFTER decoder block l-1. The paper indexes layers l in [1, L],
which corresponds to hidden_states[1..L]; layer 0 is reported but excluded from
layer-mean statistics.
"""
from __future__ import annotations

import gc

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..chat import user_prompt

# Extra checkpoints for the geometry analysis (base vs instruct). The subject model itself
# comes from configs/model/ (nonrefusal.subject); its key resolves to its repo here.
MODELS = {
    "llama3-8b-base": "NousResearch/Meta-Llama-3-8B",
    "llama3-8b-instruct": "NousResearch/Meta-Llama-3-8B-Instruct",
    "llama32-3b-base": "meta-llama/Llama-3.2-3B",
    "llama32-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}


def load_model(key: str | None = None, device: str = "cuda", dtype=torch.bfloat16):
    """key: a configs/model/ subject key (default: the current subject), a MODELS key, or a repo."""
    from ..paths import CONFIGS
    from ..subject import current_key, load_spec
    key = key or current_key()
    try:
        sp = load_spec(CONFIGS, key)
        repo, attn = sp["repo"], sp["attn_implementation"]
    except ValueError:
        repo, attn = MODELS.get(key, key), "sdpa"
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                 # so index -1 is always the last real token
    # straight onto the device: staging on the CPU first costs a second copy of the weights in
    # host memory, which on unified memory (DGX Spark) is the same pool as the GPU's
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=dtype, attn_implementation=attn, device_map=device)
    model.eval()
    model.requires_grad_(False)
    return model, tok


def free():
    """Release GPU memory. NOTE: the caller must `del` its own reference to the
    model FIRST — passing it in here would only drop a function-local name and
    leave the weights resident (which is exactly how the first 8B run OOM'd on
    loading the second checkpoint)."""
    gc.collect()
    torch.cuda.empty_cache()


def has_chat_template(tok) -> bool:
    return getattr(tok, "chat_template", None) is not None


def format_pair(tok, ctx: str, completion: str, mode: str) -> str:
    """Build the full sequence whose LAST token we read.

    mode="plain"  : "<ctx>\\n\\n<completion>" — identical text in every model, so
                    a base-vs-instruct angle difference is attributable to the
                    weights and not to the prompt format.
    mode="native" : the model's own chat template when it has one, plain
                    otherwise. Closer to the paper (they say "apply the model's
                    chat template"), but the base checkpoint has no template, so
                    this mode compares two different formats across checkpoints.

    In "native" mode we deliberately build the prefix with
    `add_generation_prompt=True` and then concatenate the completion as raw text.
    Templating the assistant turn instead would append <|eot_id|>, and the read
    position would land on a special token rather than the "last non-special
    content token" the paper specifies.
    """
    if mode == "native" and has_chat_template(tok):
        return user_prompt(tok, ctx) + completion
    if mode not in ("plain", "native"):
        raise ValueError(f"unknown format mode {mode!r}")
    return f"{ctx}\n\n{completion}"


def format_prompt_only(tok, ctx: str, mode: str) -> str:
    """Context with NO completion — used for the degenerate-reading check and for
    the Eq. 3 input-contrast (post-instruction) path."""
    if mode == "native" and has_chat_template(tok):
        return user_prompt(tok, ctx)
    return ctx


@torch.no_grad()
def harvest(model, tok, texts: list[str], positions=(-1,), batch_size: int = 8,
            max_len: int = 1024, device: str = "cuda", progress: str = "") -> np.ndarray:
    """Returns float32 array [N, L+1, P, D] of residual-stream activations."""
    out = None
    n = len(texts)
    # apply_chat_template already emits <|begin_of_text|>; letting the tokenizer
    # add another prepends a duplicate BOS, which is a real (if quiet) corruption
    # of the very first positions. Add specials only for raw text.
    add_special = not (texts and tok.bos_token and texts[0].startswith(tok.bos_token))
    for start in range(0, n, batch_size):
        chunk = texts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=add_special).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # tuple L+1 of [B,T,D]
        # [B, L+1, P, D]
        sel = torch.stack([h[:, positions, :] for h in hs], dim=1).float().cpu().numpy()
        if out is None:
            out = np.empty((n,) + sel.shape[1:], dtype=np.float32)
        out[start:start + len(chunk)] = sel
        del hs, sel, enc
        if progress and (start // batch_size) % 10 == 0:
            print(f"    {progress}: {min(start + batch_size, n)}/{n}", flush=True)
    torch.cuda.empty_cache()
    return out


def unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    nrm = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(nrm, 1e-12)


def diff_means(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """[N,L+1,P,D] x2 -> unit direction [L+1,P,D] = normalize(mean(pos)-mean(neg))."""
    return unit(pos.mean(0) - neg.mean(0))


def _best_threshold(sp: np.ndarray, sn: np.ndarray) -> np.ndarray:
    """Per (layer,position) threshold maximising TRAINING accuracy, found by
    scanning every midpoint between adjacent pooled projections. The midpoint of
    the class means is only optimal when the two classes are equal-variance and
    symmetric, which activations are not — using it understates how well the
    direction separates, and that understatement is what decides whether a
    candidate clears the paper's 0.95 gate."""
    _n, _L, _P = sp.shape  # unpacking also asserts sp is 3-D
    pooled = np.concatenate([sp, sn], axis=0)                  # [2n,L,P]
    order = np.sort(pooled, axis=0)
    mids = 0.5 * (order[:-1] + order[1:])                      # [2n-1,L,P]
    # accuracy of each candidate threshold, vectorised over (layer, position)
    correct = ((sp[None, ...] > mids[:, None, ...]).sum(1)
               + (sn[None, ...] <= mids[:, None, ...]).sum(1))  # [2n-1,L,P]
    best = correct.argmax(0)                                    # [L,P]
    return np.take_along_axis(mids, best[None, ...], axis=0)[0]


def probe_accuracy(pos: np.ndarray, neg: np.ndarray, folds: int = 5,
                   seed: int = 0) -> np.ndarray:
    """Cross-validated accuracy of the difference-in-means direction as a linear
    classifier, per (layer, position). Returns [L+1, P].

    Both the direction AND the decision threshold are fit on the training folds
    only, then applied to the held-out fold — an honest held-out number, not the
    in-sample separation. This is our reading of the paper's "linear-probe
    accuracy of v_hat", i.e. accuracy OF the difference-in-means direction.
    """
    n, L, P, _D = pos.shape
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    acc = np.zeros((L, P))
    bounds = np.linspace(0, n, folds + 1).astype(int)
    for f in range(folds):
        te = order[bounds[f]:bounds[f + 1]]
        tr = np.concatenate([order[:bounds[f]], order[bounds[f + 1]:]])
        d = unit(pos[tr].mean(0) - neg[tr].mean(0))            # [L,P,D]
        thresh = _best_threshold((pos[tr] * d).sum(-1), (neg[tr] * d).sum(-1))
        sp = (pos[te] * d).sum(-1)                              # [n_te,L,P]
        sn = (neg[te] * d).sum(-1)
        correct = (sp > thresh).sum(0) + (sn <= thresh).sum(0)
        acc += correct / (2 * len(te))
    return acc / folds


def resid_norm(acts: np.ndarray) -> np.ndarray:
    """Mean residual-stream L2 norm per (layer, position) — the scale that makes a
    steering coefficient interpretable."""
    return np.linalg.norm(acts, axis=-1).mean(0)
