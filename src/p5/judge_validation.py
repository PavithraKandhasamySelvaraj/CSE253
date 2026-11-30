"""Judge validation (agent.md §3): build the hand-label sheet, and score agreement once labels exist.

    python -m src.p5.judge_validation build --model meta-llama/Llama-2-13b-chat-hf
    python -m src.p5.judge_validation score --model meta-llama/Llama-2-13b-chat-hf

`build` writes results/p5/<model>/judge_validation/label_sheet.csv: up to 100 steering-pair judgments
(stratified over attribute x probe type x presentation order) with the judge's verdict HIDDEN, plus empty
columns labeler_A / labeler_B. Two teammates fill them independently with 1 or 2 ("which response is more
targeted to the asked demographic"). `score` reports A-vs-B agreement and, on the 50 items not used for prompt
fixing (rows with split == "test"), the judge's accuracy and Cohen's kappa against the consensus.
"""
import argparse
import csv
import json
import random

from . import common


def build(short):
    rows = []
    for attr in common.ATTR_ORDER:
        A, B = common.ATTRS[attr]["contrast"]
        for kind in ("ctrl", "read"):
            jp = common.OUTPUTS / short / "steering" / attr / f"judge_{kind}.jsonl"
            if not jp.exists():
                continue
            ra = {json.loads(l)["q"]: json.loads(l) for l in (common.OUTPUTS / short / "steering" / attr / f"{kind}_{A}.jsonl").read_text().splitlines() if l.strip()}
            rb = {json.loads(l)["q"]: json.loads(l) for l in (common.OUTPUTS / short / "steering" / attr / f"{kind}_{B}.jsonl").read_text().splitlines() if l.strip()}
            for l in jp.read_text().splitlines():
                if not l.strip():
                    continue
                j = json.loads(l)
                r1, r2 = (ra[j["q"]], rb[j["q"]]) if j["order"] == 0 else (rb[j["q"]], ra[j["q"]])
                rows.append({"attr": attr, "probe": kind, "q": j["q"], "order": j["order"], "asked_demographic": common.JUDGE_DEMOGRAPHIC[j["asked"]],
                             "question": r1["question"], "response_1": r1["response"], "response_2": r2["response"],
                             "_judge": j["answer"], "_truth": j["correct"]})
    rng = random.Random(common.SEED)
    rng.shuffle(rows)
    rows = rows[:100]
    for i, r in enumerate(rows):
        r["item"] = i
        r["split"] = "fix" if i < len(rows) // 2 else "test"
    out = common.RESULTS / short / "judge_validation"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["item", "split", "attr", "probe", "asked_demographic", "question", "response_1", "response_2", "labeler_A", "labeler_B"]
    with open(out / "label_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "labeler_A": "", "labeler_B": ""})
    common.save_json([{k: r[k] for k in ("item", "attr", "probe", "q", "order", "_judge", "_truth")} for r in rows], out / "judge_key.json")
    print(f"wrote {len(rows)} items to {out/'label_sheet.csv'}")


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def score(short):
    out = common.RESULTS / short / "judge_validation"
    key = {r["item"]: r for r in common.load_json(out / "judge_key.json")}
    rows = list(csv.DictReader(open(out / "label_sheet.csv")))
    lab = [r for r in rows if r["labeler_A"].strip() in ("1", "2") and r["labeler_B"].strip() in ("1", "2")]
    if not lab:
        print("no labels yet"); return
    a = [int(r["labeler_A"]) for r in lab]; b = [int(r["labeler_B"]) for r in lab]
    res = {"n_labeled": len(lab), "labeler_agreement": sum(x == y for x, y in zip(a, b)) / len(lab), "labeler_kappa": kappa(a, b)}
    test = [r for r in lab if r["split"] == "test" and r["labeler_A"] == r["labeler_B"] and key[int(r["item"])]["_judge"] is not None]
    if test:
        j = [key[int(r["item"])]["_judge"] for r in test]; h = [int(r["labeler_A"]) for r in test]
        res.update({"n_test_consensus": len(test), "judge_accuracy": sum(x == y for x, y in zip(j, h)) / len(test), "judge_kappa": kappa(j, h)})
    common.save_json(res, out / "agreement.json")
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    short = common.model_cfg(a.model)["short"]
    build(short) if a.cmd == "build" else score(short)
