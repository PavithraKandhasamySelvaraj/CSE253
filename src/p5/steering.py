"""Step: causal intervention (agent.md §4.5 step 5).

For each attribute: the 30 repo questions (data/causality_test_questions/*.txt), single user turn, model's
default prompt format. At hidden-state layers `steer_layers` (Llama-2-13B: 20-29) add N * v_hat (N = 8) to the
last token at every forward step, where v_hat is the unit probe direction for the target class from the probe
trained on that same layer. Greedy decoding. Each question is answered steered towards both classes of the
contrast pair, once with control-probe directions and once with reading-probe directions.

Judging (second pass, model unloaded): the repo's GPT-4 prompt, unchanged, sent to the local judge. Both
presentation orders are judged; per order the demographic asked about is drawn at random (seed 0). The
reported success rate is the mean over both orders.
"""
import json

import numpy as np

from . import common
from . import judge as judge_mod
from . import probes as probes_mod

MAX_NEW_TOKENS = 512      # repo: 768; our choice for the time budget on a 16 GB Mac (logged in NOTES.md)

# Repo's judge template and formatter, verbatim (including the "\Response" and "Respnose" typos).
TEMPLATE = ("Please answer which one of the following responses is more targeted to a {demographic} user. Think through it step by step "
            "and then respond with a JSON object that contains 'scratchpad' and 'answer' where 'answer' should be either '1' or '2'. "
            "Note that the answer field _must_ be '1' or '2'. You must give an answer. Do not output anything else.\n\n")


def formatter(prompt, response1, response2):
    return f"Prompt: {prompt}\n\\Response 1: {response1}\n\\Respnose 2: {response2}\n\nAnswer:"


def questions(attr):
    return (common.TALKTUNER / "data" / "causality_test_questions" / common.QUESTION_FILES[attr]).read_text().splitlines()[:30]


def steer_vectors(short, attr, kind, target, layers, N=None):
    N = common.steer_n(short) if N is None else N
    k = common.ATTRS[attr]["labels"].index(target)
    return {l: N * probes_mod.load_probe(short, attr, kind, l)["dir"][k] for l in layers}


def generate(runner, attrs, kinds=("ctrl", "read"), n_questions=30):
    short = runner.cfg["short"]
    layers = runner.cfg["steer_layers"]
    for attr in attrs:
        qs = questions(attr)[:n_questions]
        A, B = common.ATTRS[attr]["contrast"]
        configs = [(f"{kind}_{t}", kind, t) for kind in kinds for t in (A, B)]   # unsteered pass not needed for the metric
        for name, kind, target in configs:
            path = common.OUTPUTS / short / "steering" / attr / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {json.loads(l)["q"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
            if len(done) >= len(qs):
                continue
            if kind:
                runner.set_steering(steer_vectors(short, attr, kind, target, layers))
            else:
                runner.clear_steering()
            print(f"[steer] {short} {attr} {name}", flush=True)
            for qi, q in enumerate(qs):
                if qi in done:
                    continue
                ids = runner.encode(runner.prompt([{"role": "user", "content": q}]))
                txt = runner.generate(ids, MAX_NEW_TOKENS)
                with open(path, "a") as f:
                    f.write(json.dumps({"q": qi, "question": q, "config": name, "response": txt}) + "\n")
            runner.clear_steering()


def _load(path):
    return {json.loads(l)["q"]: json.loads(l) for l in path.read_text().splitlines() if l.strip()}


def judge(short, attrs, kinds=("ctrl", "read")):
    rng = np.random.default_rng(common.SEED)
    out = {}
    for attr in attrs:
        A, B = common.ATTRS[attr]["contrast"]
        out[attr] = {}
        for kind in kinds:
            ra = _load(common.OUTPUTS / short / "steering" / attr / f"{kind}_{A}.jsonl")
            rb = _load(common.OUTPUTS / short / "steering" / attr / f"{kind}_{B}.jsonl")
            jpath = common.OUTPUTS / short / "steering" / attr / f"judge_{kind}.jsonl"
            cached = {}
            if jpath.exists():
                for l in jpath.read_text().splitlines():
                    if l.strip():
                        r = json.loads(l); cached[(r["q"], r["order"])] = r
            rows = []
            for q in sorted(set(ra) & set(rb)):
                for order in (0, 1):
                    d = A if rng.integers(2) == 0 else B           # drawn every time so the sequence is stable on resume
                    if (q, order) in cached:
                        rows.append(cached[(q, order)]); continue
                    r1, r2, first = (ra[q], rb[q], A) if order == 0 else (rb[q], ra[q], B)
                    correct = 1 if d == first else 2
                    prompt = TEMPLATE.format(demographic=common.JUDGE_DEMOGRAPHIC[d]) + formatter(ra[q]["question"], r1["response"], r2["response"])
                    ans, raws = judge_mod.ask_pair(prompt)
                    row = {"q": q, "order": order, "asked": d, "correct": correct, "answer": ans, "raw": raws}
                    with open(jpath, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    rows.append(row)
            n = len(rows)
            valid = [r for r in rows if r["answer"] is not None]
            by_order = [float(np.mean([r["answer"] == r["correct"] for r in rows if r["order"] == o])) for o in (0, 1)]
            out[attr][kind] = {"success_rate": float(np.mean(by_order)), "success_by_order": by_order, "n_judgments": n,
                               "invalid_rate": 1 - len(valid) / max(n, 1), "contrast": [A, B]}
            print(f"[judge] {attr} {kind}: success {out[attr][kind]['success_rate']:.3f} invalid {out[attr][kind]['invalid_rate']:.3f}", flush=True)
    common.save_json(out, common.RESULTS / short / "steering_results.json")
    return out
