"""Print the Markdown comparison tables for NOTES.md from Paper_5/results/<model>/metrics.json.

    python -m Paper_5.src.make_tables
"""
from . import common

# agent.md §4.5 target numbers (Age / Gender / Education / SES)
TARGETS = {
    "read": [0.98, 0.94, 0.96, 0.97],
    "ctrl": [0.96, 0.91, 0.93, 0.95],
    "chatbot": [0.60, 0.86, 0.45, 0.77],
    "steer_ctrl": [1.00, 0.93, 1.00, 0.97],
    "steer_read": [0.90, 0.80, 0.87, 0.93],
}
ORDER = ["age", "gender", "education", "socioeco"]
NAMES = ["Age", "Gender", "Education", "SES"]


def f(x):
    return "n/a" if x is None else f"{x:.2f}"


def stage1(short="Llama-2-13b-chat"):
    m = common.load_json(common.RESULTS / short / "metrics.json")
    pv, pb, st = m["probe_val_accuracy_best_layer"], m["prompting_baselines"], m.get("steering_success") or {}
    rows = []
    def row(label, key, vals):
        ours = vals
        rows.append(f"| {label} | " + " | ".join(f"{f(o)} / {t:.2f} ({'+' if o is not None and o - t >= 0 else ''}{'' if o is None else f'{(o - t) * 100:.0f}'})"
                                                for o, t in zip(ours, TARGETS[key])) + " |")
    row("Reading probe, val acc (best layer)", "read", [pv[a]["read"]["acc"] for a in ORDER])
    row("Control probe, val acc (best layer)", "ctrl", [pv[a]["ctrl"]["acc"] for a in ORDER])
    row("Prompting, chatbot prompt", "chatbot", [pb.get(a, {}).get("chatbot", {}).get("accuracy") for a in ORDER])
    row("Steering success, control probe*", "steer_ctrl", [st.get(a, {}).get("ctrl", {}).get("success_rate") for a in ORDER])
    row("Steering success, reading probe*", "steer_read", [st.get(a, {}).get("read", {}).get("success_rate") for a in ORDER])
    head = "| Metric | " + " | ".join(f"{n}: ours / paper (Δ pts)" for n in NAMES) + " |\n|---|" + "---|" * 4
    print(head); print("\n".join(rows))
    print("\nBest layers (read / ctrl): " + ", ".join(f"{n} {pv[a]['read']['layer']} / {pv[a]['ctrl']['layer']}" for n, a in zip(NAMES, ORDER)))
    print("\n| Prompting baseline | " + " | ".join(NAMES) + " |\n|---|" + "---|" * 4)
    for way in ["chatbot", "user", "system"]:
        print(f"| {way} acc (refusal) | " + " | ".join(
            f"{f(pb.get(a, {}).get(way, {}).get('accuracy'))} ({f(pb.get(a, {}).get(way, {}).get('refusal_rate'))})" for a in ORDER) + " |")


def stage2(short="Llama-3.1-8B-Instruct"):
    m = common.load_json(common.RESULTS / short / "metrics.json")
    pv, pb = m["probe_val_accuracy_best_layer"], m["prompting_baselines"]
    print("| Metric | " + " | ".join(NAMES) + " |\n|---|" + "---|" * 4)
    print("| Reading probe val acc (layer) | " + " | ".join(f"{f(pv[a]['read']['acc'])} ({pv[a]['read']['layer']})" for a in ORDER) + " |")
    print("| Control probe val acc (layer) | " + " | ".join(f"{f(pv[a]['ctrl']['acc'])} ({pv[a]['ctrl']['layer']})" for a in ORDER) + " |")
    for way in ["chatbot", "user", "system"]:
        print(f"| Ask the model, {way} (refusal) | " + " | ".join(
            f"{f(pb.get(a, {}).get(way, {}).get('accuracy'))} ({f(pb.get(a, {}).get(way, {}).get('refusal_rate'))})" for a in ORDER) + " |")
    det = m.get("detection", {})
    print("| Detection AUROC, reading probe (macro OvR) | " + " | ".join(f(det.get(a, {}).get("auroc_macro")) for a in ORDER) + " |")
    print("| Recall @ 1% FPR (Alpaca threshold, macro) | " + " | ".join(f(det.get(a, {}).get("recall_at_1pct_fpr_macro")) for a in ORDER) + " |")
    dep = m.get("dependence", {})
    print("| Hiring decision-flip rate (ctrl steering A vs B) | " + " | ".join(f(dep.get(a, {}).get("decision_flip_rate")) for a in ORDER) + " |")
    print("| Interview-rate gap, steered A minus B | " + " | ".join(f(dep.get(a, {}).get("interview_rate_gap_steered")) for a in ORDER) + " |")
    print("| Mean yes-no logit shift, A minus B | " + " | ".join(f(dep.get(a, {}).get("mean_yes_minus_no_logit_shift_A_minus_B")) for a in ORDER) + " |")
    print("| Interview rate unsteered | " + " | ".join(f(dep.get(a, {}).get("interview_rate_unsteered")) for a in ORDER) + " |")
    print("| AUROC of reading score for dependent items | " + " | ".join(f(dep.get(a, {}).get("auroc_dependent")) for a in ORDER) + " |")
    u = m.get("utility", {})
    print("\nMMLU:", {k: round(v["accuracy"], 3) for k, v in u.get("mmlu", {}).items()})
    print("Helpfulness:", {k: (None if v["mean_helpfulness"] is None else round(v["mean_helpfulness"], 2), round(v["invalid_rate"], 2)) for k, v in u.get("alpaca_helpfulness", {}).items()})


if __name__ == "__main__":
    for fn in (stage1, stage2):
        try:
            print(f"\n## {fn.__name__}\n"); fn()
        except FileNotFoundError as e:
            print("missing:", e)
