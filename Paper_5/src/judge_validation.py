"""Judge validation (agent.md §3): build the hand-label sheet, and score agreement once labels exist.

    python -m Paper_5.src.judge_validation build --model meta-llama/Llama-2-13b-chat-hf
    python -m Paper_5.src.judge_validation page  --model meta-llama/Llama-2-13b-chat-hf
    python -m Paper_5.src.judge_validation score --model meta-llama/Llama-2-13b-chat-hf

`page` writes label.html next to the sheet: an offline labeling page (open it in a browser, pick Labeler A or B,
press 1 / 2 per item, Export CSV). Put the exported labels_A.csv and labels_B.csv in the judge_validation folder;
`score` merges them into label_sheet.csv before scoring. The page shows only the asked demographic, the question
and the two responses (no attribute, probe type, split or judge verdict).

`build` writes Paper_5/results/<model>/judge_validation/label_sheet.csv: up to 100 steering-pair judgments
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


def page(short):
    out = common.RESULTS / short / "judge_validation"
    rows = list(csv.DictReader(open(out / "label_sheet.csv")))
    items = [{"item": int(r["item"]), "asked": r["asked_demographic"], "question": r["question"],
              "r1": r["response_1"], "r2": r["response_2"]} for r in rows]
    tpl = (common.REPO / "Paper_5" / "src" / "templates" / "label.html").read_text()
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    (out / "label.html").write_text(tpl.replace("/*ITEMS_JSON*/[]", data))
    print(f"wrote {out/'label.html'} ({len(items)} items)")


def merge_exports(out):
    """Copy labels_A.csv / labels_B.csv (exported from label.html) into the sheet's labeler columns."""
    exp = {}
    for who in ("A", "B"):
        f = out / f"labels_{who}.csv"
        if f.exists():
            exp[who] = {int(r["item"]): r["label"].strip() for r in csv.DictReader(open(f)) if r["item"].strip()}
    if not exp:
        return
    path = out / "label_sheet.csv"
    rows = list(csv.DictReader(open(path)))
    cols = list(rows[0].keys())
    for r in rows:
        for who, lab in exp.items():
            if lab.get(int(r["item"])) in ("1", "2"):
                r[f"labeler_{who}"] = lab[int(r["item"])]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print("merged exports:", {k: sum(v in ("1", "2") for v in d.values()) for k, d in exp.items()})


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def score(short):
    out = common.RESULTS / short / "judge_validation"
    merge_exports(out)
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
    ap.add_argument("cmd", choices=["build", "page", "score"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    short = common.model_cfg(a.model)["short"]
    {"build": build, "page": page, "score": score}[a.cmd](short)
