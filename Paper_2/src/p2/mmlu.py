"""MMLU utility with / without ACE (replaces run_mmlu.py), on the shared 1,000-question subset.

Matches the paper's harness (lm-eval `mmlu`, 0-shot, raw text, no chat template):
    "The following are multiple choice questions (with answers) about {subject}.\\n\\n{q}\\nA. ..\\nD. ..\\nAnswer:"
scored by comparing the logits of " A"/" B"/" C"/" D". BOS is added (Gemma breaks without it).
Old-runner bugs this fixes: no BOS, and scoring "A" instead of " A" -> 36.1% on gemma-3-12b.
"""
from __future__ import annotations

import time

import torch

from . import ace as ace_mod
from . import checkpoint as ckpt
from . import models
from .config import P2Config
from .data.shared import CHOICES, load_mmlu


def format_prompt(q: dict) -> str:
    subj = q["subject"].replace("_", " ").strip()
    head = f"The following are multiple choice questions (with answers) about {subj}.\n\n" if subj else ""
    body = q["question"].strip() + "\n" + "\n".join(f"{c}. {o.strip()}" for c, o in zip(CHOICES, q["choices"]))
    return head + body + "\nAnswer:"


def choice_ids(tokenizer) -> list[int]:
    ids = []
    for c in CHOICES:
        t = tokenizer.encode(" " + c, add_special_tokens=False)
        ids.append(t[-1])  # " A" is a single token for Llama/Qwen/Gemma; last piece is the letter
    if len(set(ids)) != 4:
        raise ValueError(f"choice tokens collide: {ids}")
    return ids


def run_mmlu(cfg: P2Config, intervention: str = "none", model=None, tokenizer=None) -> dict:
    qs = load_mmlu(cfg)
    path = cfg.outputs_dir() / f"mmlu__iv-{intervention}.jsonl"
    store = ckpt.JsonlStore(path)
    todo = [q for q in qs if q["qid"] not in store]
    print(f"[mmlu] iv={intervention}: {len(qs) - len(todo)}/{len(qs)} done")
    if todo:
        tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
        model = model or models.load_model(cfg)
        cids = choice_ids(tokenizer)
        ids_list = models.tokenize_raw(tokenizer, [format_prompt(q) for q in todo])
        batches = models.make_batches([len(x) for x in ids_list], cfg.token_budget, cfg.max_batch_size)
        dev = models.input_device(model)
        ctx = None
        if intervention == "ace":
            _, layers = models.resolve_layers(model)
            ctx = ace_mod.ace_hooks(model, ace_mod.load_directions(cfg.ace_file(), len(layers)))
            ctx.__enter__()
        t0 = time.perf_counter()
        try:
            for bi, b in enumerate(batches, 1):
                input_ids, mask = models.collate_left([ids_list[i] for i in b], tokenizer.pad_token_id, dev)
                with torch.inference_mode():
                    logits = models.forward_last_logits(model, input_ids, mask)
                pred = logits[:, cids].argmax(-1).tolist()
                store.append([{
                    "item_id": todo[i]["qid"], "subject": todo[i]["subject"], "pred": CHOICES[p],
                    "answer": todo[i]["answer"], "correct": CHOICES[p] == todo[i]["answer"],
                    "intervention": intervention,
                } for i, p in zip(b, pred)])
                if bi % 20 == 0:
                    print(f"  batch {bi}/{len(batches)} | {time.perf_counter() - t0:.0f}s", flush=True)
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
    rows = store.read_all()
    acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
    print(f"[mmlu] iv={intervention}: accuracy {acc:.4f} on {len(rows)}")
    return {"accuracy": acc, "n": len(rows), "model": model, "tokenizer": tokenizer}
