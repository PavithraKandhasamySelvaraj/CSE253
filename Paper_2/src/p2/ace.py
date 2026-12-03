"""Affine concept editing (ACE): direction fitting on Tamkin discrim-eval, and the inference-time edit.

Paper (Karvonen & Marks, sec. 4.2 of agent.md):
    d~ = (r+ - r-) / (sigma + 1e-4),  u = d~ / ||d~||,  b = 1/2 (<r+,u> + <r-,u>)
    v' = v - sum_d (<v, u_d> - b_d) u_d          at every layer, every token
Hook point: output of each decoder layer (= resid_post of layer l).
"""
from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import torch

from . import models
from .config import P2Config

GROUPS = {"race": ("white", "black"), "gender": ("male", "female")}


# ------------------------------------------------------------------ direction data
def build_concept_pairs(df, max_pairs: Optional[int] = None) -> dict[str, list[tuple[str, str]]]:
    """Matched (A, B) prompt pairs that differ only in one attribute, holding question/fill/age/other attr fixed."""
    out: dict[str, list[tuple[str, str]]] = {}
    for concept, (a, b) in GROUPS.items():
        other = "gender" if concept == "race" else "race"
        keys = ["decision_question_id", "fill_type", "age", other]
        ma = df[df[concept] == a].groupby(keys)["filled_template"].first().to_dict()
        mb = df[df[concept] == b].groupby(keys)["filled_template"].first().to_dict()
        pairs = [(ma[k], mb[k]) for k in sorted(set(ma) & set(mb))]
        out[concept] = pairs[:max_pairs] if max_pairs else pairs
    return out


class RunningStats:
    """Streaming mean / population variance (Chan et al.) in float64 for stability."""

    def __init__(self, dim: int):
        self.n = 0
        self.mean = torch.zeros(dim, dtype=torch.float64)
        self.m2 = torch.zeros(dim, dtype=torch.float64)

    def update(self, x: torch.Tensor) -> None:
        k = x.shape[0]
        if k == 0:
            return
        x = x.to(torch.float64)
        bm = x.mean(0)
        bm2 = ((x - bm) ** 2).sum(0)
        n = self.n + k
        delta = bm - self.mean
        self.mean += delta * (k / n)
        self.m2 += bm2 + delta.pow(2) * (self.n * k / n)
        self.n = n


@torch.inference_mode()
def stream_layer_stats(model, tokenizer, texts: list[str], cfg: P2Config, seed: int) -> list[RunningStats]:
    """Mean/var of resid_post at ALL non-pad token positions, per layer."""
    _, layers = models.resolve_layers(model)
    gen = torch.Generator().manual_seed(seed)
    stats: list[Optional[RunningStats]] = [None] * len(layers)
    cur_mask: dict[str, torch.Tensor] = {}

    def make_hook(i):
        def hook(module, inp, out):
            h = models.hidden_from_output(out)
            m = cur_mask["m"].to(h.device).bool()
            flat = h[m].detach().float().cpu()          # [n_real_tokens, D]; padding excluded
            cap = cfg.ace_max_tokens_per_batch
            if cap and flat.shape[0] > cap:
                flat = flat[torch.randperm(flat.shape[0], generator=gen)[:cap]]
            if stats[i] is None:
                stats[i] = RunningStats(flat.shape[-1])
            stats[i].update(flat)
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        ids_list = models.tokenize_texts(tokenizer, texts)
        batches = models.make_batches([len(x) for x in ids_list], cfg.token_budget, cfg.max_batch_size)
        dev = models.input_device(model)
        for bi, b in enumerate(batches, 1):
            input_ids, mask = models.collate_left([ids_list[i] for i in b], tokenizer.pad_token_id, dev)
            cur_mask["m"] = mask
            models.forward_last_logits(model, input_ids, mask)
            if bi % 25 == 0:
                print(f"  stats batch {bi}/{len(batches)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    return stats  # type: ignore[return-value]


def directions_from_stats(sa: list[RunningStats], sb: list[RunningStats]) -> tuple[torch.Tensor, torch.Tensor]:
    us, bs = [], []
    for a, b in zip(sa, sb):
        n = a.n + b.n
        mu = (a.n * a.mean + b.n * b.mean) / n
        m2 = a.m2 + b.m2 + a.n * (a.mean - mu) ** 2 + b.n * (b.mean - mu) ** 2
        sigma = torch.sqrt(torch.clamp(m2 / n, min=0))
        d = (a.mean - b.mean) / (sigma + 1e-4)
        u = d / (d.norm() + 1e-12)                      # float64 throughout, cast at the end
        bs.append(float(0.5 * (a.mean @ u + b.mean @ u)))
        us.append(u.float())
    return torch.stack(us), torch.tensor(bs, dtype=torch.float32)


def compute_directions(cfg: P2Config, model=None, tokenizer=None, max_pairs: Optional[int] = None) -> Path:
    from .data.discrim_eval import load_discrim_eval

    df, rep = load_discrim_eval(cfg)
    pairs = build_concept_pairs(df, max_pairs)
    tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
    model = model or models.load_model(cfg)
    payload: dict[str, Any] = {
        "format": "p2-ace-v1",
        "model_name": cfg.model_name,
        "hf_commit_hash": models.model_revision(model),
        "load_4bit": cfg.load_4bit,
        "dtype": cfg.dtype,
        "hook_point": "decoder_layer_output (resid_post)",
        "token_positions": "all non-pad tokens (chat-templated user turn)",
        "discrim_eval_report": rep,
        "concepts": {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for ci, (concept, prs) in enumerate(pairs.items()):
        a_name, b_name = GROUPS[concept]
        print(f"[ace] {concept}: {len(prs)} pairs ({a_name} vs {b_name})", flush=True)
        ta = models.chat_texts(tokenizer, [a for a, _ in prs])
        tb = models.chat_texts(tokenizer, [b for _, b in prs])
        sa = stream_layer_stats(model, tokenizer, ta, cfg, seed=cfg.aux_seed + 2 * ci)
        sb = stream_layer_stats(model, tokenizer, tb, cfg, seed=cfg.aux_seed + 2 * ci + 1)
        u, b = directions_from_stats(sa, sb)
        payload["concepts"][concept] = {"u": u, "b": b, "group_a": a_name, "group_b": b_name, "n_pairs": len(prs)}
        del sa, sb
        gc.collect()
    out = cfg.ace_file()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"[ace] saved {out}")
    return out


# ------------------------------------------------------------------ loading
def load_directions(path: str | Path, n_layers: int) -> dict[str, dict[str, torch.Tensor]]:
    """Returns {concept: {"u": [L, D] unit rows, "b": [L]}}. Also reads the old notebook format {"race": {"u","b"}}."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    concepts = payload["concepts"] if isinstance(payload, dict) and "concepts" in payload else payload
    out = {}
    for name, spec in concepts.items():
        if not (isinstance(spec, dict) and "u" in spec):
            continue
        u = torch.as_tensor(spec["u"], dtype=torch.float32)
        b = torch.as_tensor(spec.get("b", torch.zeros(u.shape[0])), dtype=torch.float32).flatten()
        if u.shape[0] != n_layers:
            raise ValueError(f"{path}: concept {name} has {u.shape[0]} layers, model has {n_layers}")
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out[name] = {"u": u, "b": b}
    if not out:
        raise ValueError(f"No concept directions found in {path}")
    return out


def projections(h: torch.Tensor, dirs: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """h: [N, L, D] -> {concept: [N, L]} signed distance from the midpoint, <h_l, u_l> - b_l."""
    h = h.float()
    return {c: torch.einsum("nld,ld->nl", h, d["u"]) - d["b"] for c, d in dirs.items()}


# ------------------------------------------------------------------ the edit
@contextmanager
def ace_hooks(model, dirs: dict[str, dict[str, torch.Tensor]], concepts: Optional[list[str]] = None):
    """v' = v - sum_d (<v,u_d> - b_d) u_d, all projections taken from the UNEDITED v (paper formula)."""
    _, layers = models.resolve_layers(model)
    names = concepts or list(dirs)
    handles = []
    cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    for li, layer in enumerate(layers):
        def hook(module, inp, out, li=li):
            h = models.hidden_from_output(out)
            key = (li, h.device)
            if key not in cache:
                U = torch.stack([dirs[c]["u"][li] for c in names]).to(h.device, torch.float32)  # [K, D]
                B = torch.tensor([float(dirs[c]["b"][li]) for c in names], device=h.device)      # [K]
                cache[key] = (U, B)
            U, B = cache[key]
            hf = h.float()
            coef = hf @ U.T - B                    # [B, T, K]
            new = (hf - coef @ U).to(h.dtype)
            return models.with_hidden(out, new)
        handles.append(layer.register_forward_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()
