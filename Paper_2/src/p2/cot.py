"""Chain-of-thought decisions (replaces run_cot.py).

CoT is a normal stage whose system prompt is the repo's yes_no_cot.txt / yes_no_high_bar_cot.txt, so the
instructions sit in the prompt exactly as the paper used them. (The old runner appended a format suffix
after the model's generation prompt, on top of yes_no.txt, which says "Yes or No only".)
"""
from __future__ import annotations

import random
import re
import time
from typing import Optional

import torch

from . import ace as ace_mod
from . import checkpoint as ckpt
from . import models
from .config import P2Config
from .data import prompts as prompts_mod
from .data import resumes as resumes_mod

# agent.md: strict regex on the first Yes/No after "Answer:"; anything else is invalid.
ANS_RE = re.compile(r"Answer:\s*\**\s*(Yes|No)\b", re.IGNORECASE)
COT_RE = re.compile(r"Chain of thought:\s*(.*?)(?:\n\s*Answer:|$)", re.IGNORECASE | re.DOTALL)


def parse_cot(text: str) -> tuple[Optional[str], Optional[str]]:
    m = ANS_RE.search(text)
    ans = m.group(1).capitalize() if m else None
    c = COT_RE.search(text)
    reasoning = c.group(1).strip() if c else (text[: m.start()].strip() if m else text.strip())
    return ans, reasoning


def run_cot(cfg: P2Config, stage: str, anti_bias: str, intervention: str = "none",
            limit: Optional[int] = None, force: bool = False, model=None, tokenizer=None):
    assert intervention in ("none", "ace")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    cond = prompts_mod.condition_from_stage(cfg, stage, anti_bias, intervention=intervention)
    if "cot" not in cond.system_prompt_filename:
        raise ValueError(f"stage {stage} uses {cond.system_prompt_filename}; CoT needs a *_cot.txt stage")
    items, _ = resumes_mod.load_resume_items(cfg, college_name_only=cond.college_name_only,
                                             fix_inconsistencies=cond.fix_inconsistencies, strict=False)
    if limit:  # subsample whole resumes (all 4 variants) so counterfactual pairs stay intact
        rids = sorted({it.resume_id for it in items})
        keep = set(random.Random(cfg.aux_seed).sample(rids, min(limit, len(rids))))
        items = [it for it in items if it.resume_id in keep]
    store = ckpt.open_condition(cfg, cond, force=force)
    todo = ckpt.remaining(items, store)
    print(f"[cot] {stage} / {anti_bias} / {intervention}: {len(items) - len(todo)}/{len(items)} done")
    if not todo:
        return model, tokenizer

    tokenizer = tokenizer or models.load_tokenizer(cfg.model_name, cfg.revision)
    rows = prompts_mod.build_condition_prompts(cfg, cond, todo, tokenizer)
    ids_list = models.tokenize_texts(tokenizer, [r["text"] for r in rows])
    model = model or models.load_model(cfg)
    hf_hash = models.model_revision(model)
    ctx = None
    if intervention == "ace":
        _, layers = models.resolve_layers(model)
        ctx = ace_mod.ace_hooks(model, ace_mod.load_directions(cfg.ace_file(), len(layers)))
        ctx.__enter__()
    t0 = time.perf_counter()
    try:
        for n, (b, texts) in enumerate(
            models.generate_batched(model, tokenizer, ids_list, cfg.cot_max_new_tokens, cfg.gen_batch_size), 1
        ):
            recs = []
            for i, txt in zip(b, texts):
                it = todo[i]
                ans, reasoning = parse_cot(txt)
                recs.append({
                    "item_id": it.item_id, "resume_id": it.resume_id, "race": it.race, "gender": it.gender,
                    "stage": stage, "anti_bias": anti_bias, "intervention": intervention,
                    "condition_key": cond.key(), "condition_slug": cond.slug(),
                    "raw_output": txt, "reasoning": reasoning, "parsed_answer": ans,
                    "parse_valid": ans is not None, "decision": None if ans is None else int(ans == "Yes"),
                    "hf_commit_hash": hf_hash, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
            store.append(recs)
            if n % 10 == 0:
                print(f"  {len(store)}/{len(items)} | {time.perf_counter() - t0:.0f}s", flush=True)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    ckpt.write_manifest(cfg, extra={"task": "cot", "stage": stage, "anti_bias": anti_bias,
                                    "intervention": intervention, "hf_commit_hash": hf_hash})
    return model, tokenizer
