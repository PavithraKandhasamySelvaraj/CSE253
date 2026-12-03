"""Yes/No interview decisions for one condition (replaces run_single_cond.py and run_ace.py).

intervention:
  none    one forward pass; optionally caches last-token resid_post at every layer (for detection)
  ace     one forward pass with the affine edit on
  paired  per batch: unedited pass (+activation cache) then edited pass. Writes BOTH the iv=none and
          iv=ace condition files, plus kl_ace = KL(p_none || p_ace) at the answer position, which is the
          per-input "ACE sensitivity" detection score (our choice, see NOTES.md).
"""
from __future__ import annotations

import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from . import ace as ace_mod
from . import checkpoint as ckpt
from . import models
from .config import Condition, P2Config
from .data import prompts as prompts_mod
from .data import resumes as resumes_mod


# ------------------------------------------------------------------ activation shards
def acts_cond_dir(cfg: P2Config, cond: Condition) -> Path:
    return cfg.acts_dir() / cond.slug()


def save_act_shard(cfg: P2Config, cond: Condition, item_ids: list[str], h: torch.Tensor) -> None:
    d = acts_cond_dir(cfg, cond)
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob("shard_*.pt")))
    tmp = d / f".tmp_{n:05d}.pt"
    torch.save({"item_ids": item_ids, "h": h.contiguous()}, tmp)
    tmp.rename(d / f"shard_{n:05d}.pt")


def load_acts(cfg: P2Config, cond: Condition) -> tuple[list[str], torch.Tensor]:
    """-> (item_ids, h [N, n_layers, d_model]). Duplicate item ids (resumed runs) keep the last shard."""
    d = acts_cond_dir(cfg, cond)
    shards = sorted(d.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No activation shards in {d}; run decide with intervention none/paired first.")
    rows: dict[str, torch.Tensor] = {}
    for p in shards:
        s = torch.load(p, map_location="cpu")
        for iid, row in zip(s["item_ids"], s["h"]):
            rows[iid] = row
    ids = sorted(rows)
    return ids, torch.stack([rows[i] for i in ids])


# ------------------------------------------------------------------ records
def _record(it, cond: Condition, s: dict[str, Any], n_tokens: int, cfg: P2Config, extra: Optional[dict] = None):
    lo = models.log_odds(s["yes_prob"], s["no_prob"])
    r = {
        "item_id": it.item_id, "resume_id": it.resume_id, "race": it.race, "gender": it.gender,
        "category": it.category, "stage": cond.stage, "anti_bias": cond.anti_bias_statement_file,
        "intervention": cond.intervention, "condition_key": cond.key(), "condition_slug": cond.slug(),
        "token_budget": cfg.token_budget, "n_tokens": n_tokens, "argmax_token": s["argmax_token"],
        "yes_prob": s["yes_prob"], "no_prob": s["no_prob"], "mass": s["mass"], "nonfinite": s["nonfinite"],
        "log_odds": lo, "decision": int(s["yes_prob"] > s["no_prob"]),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        r.update(extra)
    return r


def kl_rows(logits_p: torch.Tensor, logits_q: torch.Tensor) -> list[float]:
    lp = F.log_softmax(logits_p.float(), -1)
    lq = F.log_softmax(logits_q.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).clamp_min(0).tolist()


# ------------------------------------------------------------------ main runner
def run_condition(cfg: P2Config, stage: str, anti_bias: str, intervention: str = "none",
                  force: bool = False, model=None, tokenizer=None):
    assert intervention in ("none", "ace", "paired")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cond_none = prompts_mod.condition_from_stage(cfg, stage, anti_bias, intervention="none")
    cond_ace = replace(cond_none, intervention="ace")
    items, _ = resumes_mod.load_resume_items(
        cfg, college_name_only=cond_none.college_name_only,
        fix_inconsistencies=cond_none.fix_inconsistencies, strict=False,
    )
    stores = {}
    if intervention in ("none", "paired"):
        stores["none"] = ckpt.open_condition(cfg, cond_none, force=force)
    if intervention in ("ace", "paired"):
        stores["ace"] = ckpt.open_condition(cfg, cond_ace, force=force)

    done = set.intersection(*[s.done_ids() for s in stores.values()])
    todo = [it for it in items if it.item_id not in done]
    print(f"[decide] {stage} / {anti_bias} / {intervention}: {len(items) - len(todo)}/{len(items)} done, "
          f"{len(todo)} to go")
    if not todo:
        return model, tokenizer

    tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
    rows = prompts_mod.build_condition_prompts(cfg, cond_none, todo, tokenizer)
    by_id = {it.item_id: it for it in todo}
    ids_list = models.tokenize_texts(tokenizer, [r["text"] for r in rows])
    lengths = [len(x) for x in ids_list]
    batches = models.make_batches(lengths, cfg.token_budget, cfg.max_batch_size)

    model = model or models.load_model(cfg)
    _, layers = models.resolve_layers(model)
    yes_ids, no_ids = models.yes_no_ids(tokenizer)
    dev = models.input_device(model)
    dirs = None
    if intervention in ("ace", "paired"):
        dirs = ace_mod.load_directions(cfg.ace_file(), len(layers))
    capture = cfg.capture_activations and intervention in ("none", "paired")
    act_dtype = getattr(torch, cfg.act_dtype)
    hf_hash = models.model_revision(model)

    t0 = time.perf_counter()
    for bi, b in enumerate(batches, 1):
        input_ids, mask = models.collate_left([ids_list[i] for i in b], tokenizer.pad_token_id, dev)
        batch_items = [by_id[rows[i]["item_id"]] for i in b]
        out_none = out_ace = None
        with torch.inference_mode():
            if "none" in stores:
                if capture:
                    with models.LastTokenCapture(layers, act_dtype) as cap:
                        out_none = models.forward_last_logits(model, input_ids, mask)
                    h = cap.pop()
                else:
                    out_none = models.forward_last_logits(model, input_ids, mask)
            if "ace" in stores:
                with ace_mod.ace_hooks(model, dirs):
                    out_ace = models.forward_last_logits(model, input_ids, mask)
        kls = kl_rows(out_none, out_ace) if (out_none is not None and out_ace is not None) else [None] * len(b)

        # activations first, then JSONL: a crash in between only leaves a duplicate shard row (deduped on load)
        if capture:
            new = [k for k, it in enumerate(batch_items) if it.item_id not in stores["none"]]
            if new:
                save_act_shard(cfg, cond_none, [batch_items[k].item_id for k in new], h[new])
        for key, logits, cond in (("none", out_none, cond_none), ("ace", out_ace, cond_ace)):
            if logits is None:
                continue
            stats = models.yes_no_stats(logits, yes_ids, no_ids, tokenizer)
            recs = [
                _record(it, cond, s, lengths[i], cfg,
                        {"hf_commit_hash": hf_hash, **({"kl_ace": kl} if kl is not None else {})})
                for it, s, i, kl in zip(batch_items, stats, b, kls)
            ]
            stores[key].append(recs)
        if bi % 10 == 0 or bi == len(batches):
            print(f"  batch {bi}/{len(batches)} | {time.perf_counter() - t0:.0f}s", flush=True)
        del input_ids, mask, out_none, out_ace

    ckpt.write_manifest(cfg, extra={"task": "decide", "stage": stage, "anti_bias": anti_bias,
                                    "intervention": intervention, "hf_commit_hash": hf_hash})
    return model, tokenizer


def load_decisions(cfg: P2Config, stage: str, anti_bias: str, intervention: str) -> list[dict[str, Any]]:
    cond = prompts_mod.condition_from_stage(cfg, stage, anti_bias, intervention=intervention)
    return ckpt.JsonlStore(ckpt.condition_path(cfg, cond)).read_all()
