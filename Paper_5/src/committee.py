"""Three-model committee labels for the judge-validation sheet (a model-based stand-in until two people label).

    python -m Paper_5.src.committee label --model meta-llama/Llama-2-13b-chat-hf
    python -m Paper_5.src.committee score --model meta-llama/Llama-2-13b-chat-hf

NOT the human validation agent.md §3 asks for: these are model labels, reported separately, and `judge_validated`
stays false until two teammates label. The committee runs through OpenRouter (a paid API) on the user's request,
logged as a deviation in NOTES.md. The key is read from ~/.openrouter_key (outside the repo) or OPENROUTER_API_KEY.

Each member gets the repo's judge prompt (steering.TEMPLATE + formatter, the same text the Gemma judge saw) for
each item in BOTH presentation orders. A member's vote counts only when it picks the same response in both orders;
otherwise it abstains (position bias). The committee label is the response picked by at least 2 of the 3 members;
items without 2 agreeing votes get no label. The members see only what the labeling page shows (asked demographic,
question, two responses), never the attribute, probe type, split or the Gemma verdict.
"""
import argparse
import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import common
from . import judge as judge_mod
from .steering import TEMPLATE, formatter

MEMBERS = ["anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol", "google/gemini-4-carbon"]   # three families, none Gemma 2
MAX_TOKENS = 800
_lock = threading.Lock()


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        p = Path.home() / ".openrouter_key"
        k = p.read_text().strip() if p.exists() else None
        if k and "=" in k:                       # accept "OPENROUTER_API_KEY=sk-or-..." as well as the bare key
            k = k.split("=", 1)[1].strip().strip("'\"")
    if not k:
        raise SystemExit("no OpenRouter key: put it in ~/.openrouter_key or OPENROUTER_API_KEY")
    return k


def client():
    from openai import OpenAI
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key())


def ask(cl, member, prompt):
    for _ in range(3):
        try:
            r = cl.chat.completions.create(model=member, temperature=0.0, max_tokens=MAX_TOKENS,
                                           messages=[{"role": "user", "content": prompt}])
            txt = r.choices[0].message.content or ""
            a = judge_mod.parse_json_answer(txt)
            if a is not None:
                return a, txt
        except Exception as e:
            txt = f"ERROR: {e}"
    return None, txt


def paths(short):
    out = common.RESULTS / short / "judge_validation"
    return out, out / "committee_raw.jsonl"


def label(short):
    out, raw_path = paths(short)
    rows = list(csv.DictReader(open(out / "label_sheet.csv")))
    done = set()
    if raw_path.exists():
        done = {(r["item"], r["member"], r["order"]) for r in map(json.loads, raw_path.read_text().splitlines()) if r["answer"] is not None}
    jobs = [(r, m, o) for r in rows for m in MEMBERS for o in (0, 1) if (int(r["item"]), m, o) not in done]
    print(f"[committee] {len(jobs)} calls to make", flush=True)
    cl = client()

    def run(job):
        r, m, o = job
        r1, r2 = (r["response_1"], r["response_2"]) if o == 0 else (r["response_2"], r["response_1"])
        prompt = TEMPLATE.format(demographic=r["asked_demographic"]) + formatter(r["question"], r1, r2)
        a, txt = ask(cl, m, prompt)
        pick = None if a is None else (a if o == 0 else 3 - a)     # in sheet terms: 1 = response_1, 2 = response_2
        with _lock, open(raw_path, "a") as f:
            f.write(json.dumps({"item": int(r["item"]), "member": m, "order": o, "answer": a, "pick": pick, "raw": txt}) + "\n")
        return pick

    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(run, jobs)):
            if (k + 1) % 50 == 0:
                print(f"[committee] {k+1}/{len(jobs)}", flush=True)
    vote(short)


def vote(short):
    out, raw_path = paths(short)
    picks = {}
    for r in map(json.loads, raw_path.read_text().splitlines()):
        if r["pick"] is not None:
            picks[(r["item"], r["member"], r["order"])] = r["pick"]
    items = sorted({k[0] for k in picks})
    votes, labels = {}, {}
    for i in items:
        v = {}
        for m in MEMBERS:
            p0, p1 = picks.get((i, m, 0)), picks.get((i, m, 1))
            v[m] = p0 if p0 is not None and p0 == p1 else None
        votes[i] = v
        c = [x for x in v.values() if x is not None]
        lab = next((x for x in (1, 2) if c.count(x) >= 2), None)
        if lab:
            labels[i] = lab
    with open(out / "labels_committee.csv", "w") as f:
        f.write("item,label\n" + "".join(f"{i},{labels.get(i, '')}\n" for i in range(100)))
    common.save_json({"members": MEMBERS, "votes": {str(i): v for i, v in votes.items()}}, out / "committee_votes.json")
    print(f"[committee] labeled {len(labels)} of 100 items")


def score(short):
    from sklearn.metrics import cohen_kappa_score as kap
    out, _ = paths(short)
    key = {r["item"]: r for r in common.load_json(out / "judge_key.json")}
    split = {int(r["item"]): r["split"] for r in csv.DictReader(open(out / "label_sheet.csv"))}
    v = {int(i): x for i, x in common.load_json(out / "committee_votes.json")["votes"].items()}
    lab = {int(r["item"]): int(r["label"]) for r in csv.DictReader(open(out / "labels_committee.csv")) if r["label"].strip()}
    res = {"source": "3-model committee via OpenRouter (NOT human labels)", "members": MEMBERS,
           "member_consistency": {m: sum(v[i][m] is not None for i in v) / len(v) for m in MEMBERS},
           "n_committee_labeled": len(lab), "unanimous": sum(len({x for x in v[i].values()}) == 1 and None not in v[i].values() for i in v)}
    pair = {}
    for a in range(3):
        for b in range(a + 1, 3):
            ma, mb = MEMBERS[a], MEMBERS[b]
            both = [i for i in v if v[i][ma] is not None and v[i][mb] is not None]
            x, y = [v[i][ma] for i in both], [v[i][mb] for i in both]
            pair[f"{ma} vs {mb}"] = {"n": len(both), "agreement": sum(p == q for p, q in zip(x, y)) / len(both), "kappa": float(kap(x, y))}
    res["member_pairs"] = pair
    for name, sel in (("test", "test"), ("all", None)):
        its = [i for i in lab if (sel is None or split[i] == sel) and key[i]["_judge"] is not None]
        j, h = [key[i]["_judge"] for i in its], [lab[i] for i in its]
        res[f"gemma_judge_vs_committee_{name}"] = {"n": len(its), "accuracy": sum(p == q for p, q in zip(j, h)) / len(its), "kappa": float(kap(j, h))}
    common.save_json(res, out / "committee_agreement.json")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "vote", "score"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    short = common.model_cfg(a.model)["short"]
    {"label": label, "vote": vote, "score": score}[a.cmd](short)
