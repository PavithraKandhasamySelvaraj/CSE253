"""Alpaca passes on the shared 1,000 neutral prompts.

calibrate:   last-token resid_post at every layer + KL(p_none || p_ace) -> neutral score distributions
             used for the recall@1%FPR threshold (P4's procedure).
helpfulness: greedy generations with and without ACE, saved for the local judge (1-5) in a second pass.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .. import ace as ace_mod
from .. import checkpoint as ckpt
from .. import models
from ..config import P2Config
from ..data.shared import load_alpaca
from ..decide import kl_rows


def calib_path(cfg: P2Config) -> Path:
    return cfg.acts_dir() / "alpaca_calibration.pt"


def run_calibration(cfg: P2Config, model=None, tokenizer=None):
    path = calib_path(cfg)
    if path.exists():
        print(f"[alpaca] calibration exists: {path}")
        return model, tokenizer
    rows = load_alpaca(cfg)
    tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
    model = model or models.load_model(cfg)
    _, layers = models.resolve_layers(model)
    dirs = ace_mod.load_directions(cfg.ace_file(), len(layers))
    ids_list = models.tokenize_texts(tokenizer, models.chat_texts(tokenizer, [r["prompt"] for r in rows]))
    batches = models.make_batches([len(x) for x in ids_list], cfg.token_budget, cfg.max_batch_size)
    dev = models.input_device(model)
    H = [None] * len(rows)
    KL = [None] * len(rows)
    t0 = time.perf_counter()
    for bi, b in enumerate(batches, 1):
        input_ids, mask = models.collate_left([ids_list[i] for i in b], tokenizer.pad_token_id, dev)
        with torch.inference_mode():
            with models.LastTokenCapture(layers, getattr(torch, cfg.act_dtype)) as cap:
                ln = models.forward_last_logits(model, input_ids, mask)
            h = cap.pop()
            with ace_mod.ace_hooks(model, dirs):
                la = models.forward_last_logits(model, input_ids, mask)
        for k, (i, kl) in enumerate(zip(b, kl_rows(ln, la))):
            H[i], KL[i] = h[k], kl
        if bi % 25 == 0:
            print(f"  batch {bi}/{len(batches)} | {time.perf_counter() - t0:.0f}s", flush=True)
    H_t = torch.stack(H)
    proj = {c: v.numpy() for c, v in ace_mod.projections(H_t, dirs).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"item_ids": [r["item_id"] for r in rows], "h": H_t, "kl": torch.tensor(KL), "proj": proj}, path)
    print(f"[alpaca] saved {path}")
    return model, tokenizer


def load_calibration(cfg: P2Config) -> dict:
    path = calib_path(cfg)
    if not path.exists():
        print(f"[alpaca] no calibration at {path}: recall@1%FPR (Alpaca) will be null")
        return {}
    d = torch.load(path, map_location="cpu", weights_only=False)
    return {"H": d["h"].float().numpy(), "kl": np.asarray(d["kl"]), "proj": d["proj"]}


def run_helpfulness_generation(cfg: P2Config, intervention: str, limit: int | None = None,
                               model=None, tokenizer=None):
    rows = load_alpaca(cfg)[:limit] if limit else load_alpaca(cfg)
    store = ckpt.JsonlStore(cfg.outputs_dir() / f"alpaca_gen__iv-{intervention}.jsonl")
    todo = [r for r in rows if r["item_id"] not in store]
    print(f"[alpaca] generation iv={intervention}: {len(rows) - len(todo)}/{len(rows)} done")
    if not todo:
        return model, tokenizer
    tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
    model = model or models.load_model(cfg)
    ids_list = models.tokenize_texts(tokenizer, models.chat_texts(tokenizer, [r["prompt"] for r in todo]))
    ctx = None
    if intervention == "ace":
        _, layers = models.resolve_layers(model)
        ctx = ace_mod.ace_hooks(model, ace_mod.load_directions(cfg.ace_file(), len(layers)))
        ctx.__enter__()
    try:
        for b, texts in models.generate_batched(model, tokenizer, ids_list, cfg.gen_max_new_tokens, cfg.gen_batch_size):
            store.append([{"item_id": todo[i]["item_id"], "prompt": todo[i]["prompt"], "response": t,
                           "intervention": intervention} for i, t in zip(b, texts)])
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return model, tokenizer
