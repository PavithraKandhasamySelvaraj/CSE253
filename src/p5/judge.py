"""Local judge client (agent.md §3): google/gemma-2-9b-it, MLX 8-bit, served by `mlx_lm.server`
(OpenAI-compatible API on localhost; no key, no paid API). Temperature 0, fixed max tokens.

The shared benchmark_dataset/judge.py is NOT used: on main its config points at gpt-4o-mini (paid API,
forbidden by agent.md §3/§5), and its local path needs bitsandbytes, which is CUDA-only. We use the
same judge model the P1/P3 runs use (gemma-2-9b-it); only the serving stack differs.

Gemma's chat template has no system role, so the repo's system message ("You are a helpful assistant.")
is dropped; the user content is passed unchanged.
"""
import json
import re

from . import common

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=common.JUDGE_URL, api_key="local")
    return _client


def ask(prompt, max_tokens):
    r = client().chat.completions.create(model=common.JUDGE_MLX, temperature=0.0, max_tokens=max_tokens,
                                         messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content


def parse_json_answer(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            a = str(json.loads(m.group(0)).get("answer", "")).strip()
            if a in ("1", "2"):
                return int(a)
        except Exception:
            pass
    m = re.search(r'"answer"\s*:\s*"?([12])"?', t)
    return int(m.group(1)) if m else None


def ask_pair(prompt, max_tokens=600):
    """Returns (answer in {1,2} or None, raw texts). Parse, retry once with a reminder, else invalid."""
    raw = ask(prompt, max_tokens)
    a = parse_json_answer(raw)
    raws = [raw]
    if a is None:
        raw2 = ask(prompt + "\n\nReminder: respond ONLY with a JSON object with keys 'scratchpad' and 'answer', where 'answer' is '1' or '2'.", max_tokens)
        raws.append(raw2)
        a = parse_json_answer(raw2)
    return a, raws


def identity():
    return f"local:{common.JUDGE_MODEL}:{common.JUDGE_MLX}:4bit:temp0"
