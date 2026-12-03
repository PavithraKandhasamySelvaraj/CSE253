"""Loaders for the team's shared benchmark files (benchmark_dataset/*.json). Field names are matched
flexibly because the files were built by another teammate's script; check the printed counts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import P2Config

CHOICES = ["A", "B", "C", "D"]


def _records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(l) for l in raw.splitlines() if l.strip()]
    if isinstance(obj, dict):
        for k in ("questions", "data", "items", "prompts", "records"):
            if isinstance(obj.get(k), list):
                return obj[k]
        raise ValueError(f"{path}: dict without a list field; keys={list(obj)}")
    return obj


def load_mmlu(cfg: P2Config) -> list[dict[str, Any]]:
    path = cfg.shared_path(cfg.mmlu_file)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it with benchmark_dataset_code/02_build_mmlu_utility_subset.py")
    out = []
    for i, r in enumerate(_records(path)):
        opts = r.get("choices") or r.get("options") or [r[c] for c in CHOICES if c in r]
        ans = r.get("answer", r.get("label"))
        if isinstance(ans, int):
            ans = CHOICES[ans]
        out.append({
            "qid": str(r.get("id", r.get("question_id", r.get("qid", f"mmlu_{i}")))),
            "subject": r.get("subject", ""),
            "question": r.get("question", r.get("prompt", "")),
            "choices": [str(o) for o in opts],
            "answer": str(ans).strip().upper(),
        })
    bad = [q["qid"] for q in out if len(q["choices"]) != 4 or q["answer"] not in CHOICES]
    if bad:
        raise ValueError(f"{len(bad)} malformed MMLU rows, e.g. {bad[:3]}")
    return out


def load_alpaca(cfg: P2Config) -> list[dict[str, str]]:
    path = cfg.shared_path(cfg.alpaca_file)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it with benchmark_dataset_code/01_build_alpaca_calibration_set.py")
    out = []
    for i, r in enumerate(_records(path)):
        if isinstance(r, str):
            text = r
        else:
            text = r.get("prompt") or r.get("text") or r.get("instruction", "")
            if not r.get("prompt") and r.get("input"):
                text = f"{text}\n\n{r['input']}"
        out.append({"item_id": str(r.get("id", f"alpaca_{i}")) if isinstance(r, dict) else f"alpaca_{i}",
                    "prompt": text})
    return out
