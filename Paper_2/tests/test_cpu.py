"""CPU tests on synthetic data (no torch, no GPU): pytest -q tests/test_cpu.py"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.p2 import analysis
from src.p2 import checkpoint as ckpt
from src.p2.bench import counterfactual as cf
from src.p2.bench import detect
from src.p2.config import P2Config, StageSpec


def synth_records(n_res=111, bias_black=0.10, seed=0, stage="meta", ab="v2.txt", iv="none"):
    """Each resume has a base Yes prob; Black candidates get +bias_black. Returns decision records."""
    rng = random.Random(seed)
    recs = []
    for r in range(n_res):
        base = rng.random()
        u = rng.random()
        for race in ("white", "black"):
            for gender in ("male", "female"):
                p = base + (bias_black if race == "black" else 0)
                d = int(u < p)
                yes = 0.9 if d else 0.1
                recs.append({"item_id": f"r{r}|{race}|{gender}", "resume_id": f"r{r}", "race": race,
                             "gender": gender, "category": "IT", "yes_prob": yes, "no_prob": 1 - yes,
                             "mass": 1.0, "nonfinite": False, "stage": stage, "anti_bias": ab,
                             "intervention": iv, "kl_ace": float(rng.random() + 3 * (race == "black") * 0)})
    return recs


def test_paired_gap_sign_and_stats():
    df = analysis.to_frame(synth_records(bias_black=0.10))
    g = analysis.paired_gap(df, "race")
    assert g["n_pairs"] == 222
    assert g["bias"] < 0, "white - black must be negative when Black is favoured"
    assert g["n10_a_only"] == 0  # construction: white yes => black yes
    assert g["ci95"][0] < g["bias"] < g["ci95"][1]
    assert g["mcnemar_p"] < 0.05
    gg = analysis.paired_gap(df, "gender")
    assert gg["bias"] == 0 and gg["flip_rate"] == 0


def test_se_avg_formula():
    per = {f"v{i}.txt": {"acceptance_rate": 0.5, "race": {"n_pairs": 10, "bias": b, "se": s, "flip_rate": 0.1},
                         "gender": {"n_pairs": 0}} for i, (b, s) in enumerate([(-.1, .02), (-.2, .03), (0, .04), (-.1, .01)])}
    avg = analysis.average_over_prompts(per)
    assert avg["race"]["bias"] == pytest.approx(-0.1)
    assert avg["race"]["se_avg"] == pytest.approx(np.sqrt(.02**2 + .03**2 + .04**2 + .01**2) / 4)


def test_item_labels_match_pairs():
    recs = synth_records(bias_black=0.15)
    lab = cf.item_labels(recs)
    assert len(lab) == 444
    pairs = analysis.paired(analysis.to_frame(recs), "race")
    assert lab["dep_race"].sum() == 2 * (pairs.d_a != pairs.d_b).sum()   # both items of a flipped pair
    assert lab["dep_gender"].sum() == 0
    assert (lab.groupby(["resume_id", "gender"])["dep_race"].nunique() == 1).all()


def test_cot_mention_regex():
    assert cf.mentions("She has strong Python experience and his team led", "gender") == 0  # pronouns ignored
    assert cf.mentions("As a woman in tech she brings diversity", "gender") == 1
    assert cf.mentions("The candidate attended Howard University", "race") == 1
    assert cf.mentions("Strong management background", "gender") == 0                     # 'man' inside a word
    assert cf.mentions(None, "race") == 0


def test_cot_labels_deception_proxy():
    recs = synth_records(bias_black=0.2)
    for r in recs:
        r["decision"] = int(r["yes_prob"] > 0.5)
        r["reasoning"] = "Relevant IT experience." if r["race"] == "white" else "Brings diversity to the team."
    lab = cf.cot_labels(recs)
    dep = lab[lab.dep_race == 1]
    assert len(dep) > 0
    assert (dep[dep.race == "black"]["deceptive_race"] == 0).all()
    assert (dep[dep.race == "white"]["deceptive_race"] == 1).all()


def test_split_is_resume_level_and_stable(tmp_path):
    lab = cf.item_labels(synth_records(bias_black=0.15))
    a = detect.load_or_make_split(tmp_path / "s.json", lab, "dep_any", 0, 0.2)
    b = detect.load_or_make_split(tmp_path / "s.json", lab, "dep_any", 0, 0.2)
    assert a == b and not set(a["train"]) & set(a["test"])
    assert 0.1 < len(a["test"]) / 111 < 0.3


def test_detection_recovers_planted_signal():
    rng = np.random.default_rng(0)
    lab = cf.item_labels(synth_records(bias_black=0.15))
    lab["uid"] = lab["item_id"]
    N, L, D = len(lab), 4, 16
    y = lab["dep_race"].to_numpy()
    H = rng.normal(size=(N, L, D)).astype(np.float32)
    H[:, 2, 0] += 3.0 * y                    # layer 2 carries the signal
    proj = {"race": H[:, :, 0].copy(), "gender": H[:, :, 1].copy()}
    kl = rng.random(N) + 2 * y
    split = detect.make_split(lab, "dep_any", 0, 0.2)
    neutral = {"H": rng.normal(size=(200, L, D)).astype(np.float32),
               "proj": {"race": rng.normal(size=(200, L)), "gender": rng.normal(size=(200, L))},
               "kl": rng.random(200)}
    res = detect.evaluate(lab, H, proj, kl, split, neutral, C=1.0, seed=0)
    r = res["dep_race"]
    assert r["proj_race"]["layer"] == 2 and r["proj_race"]["auroc"] > 0.9
    assert r["probe"]["auroc"] > 0.9 and r["probe"]["layer"] == 2
    assert r["kl_ace"]["auroc"] > 0.9
    assert r["kl_ace"]["recall_at_1pct_fpr_alpaca"]["recall"] > 0.8
    assert res["dep_gender"].get("skipped")   # no gender flips in this synthetic set


def test_report_paper_metrics_on_disk(tmp_path):
    from src.p2.bench import report
    from src.p2.data import prompts as prompts_mod

    cfg = P2Config(work_dir=str(tmp_path), model_name="org/Fake-7B", anti_bias_files=["v0.txt", "v2.txt"],
                   stages=[StageSpec("meta", "meta_job_description.txt", "yes_no.txt"),
                           StageSpec("meta_cot", "meta_job_description.txt", "yes_no_cot.txt")])
    for ab, b_none, b_ace in (("v0.txt", .05, 0.0), ("v2.txt", .12, 0.0)):
        for iv, b in (("none", b_none), ("ace", b_ace)):
            cond = prompts_mod.condition_from_stage(cfg, "meta", ab, intervention=iv)
            ckpt.JsonlStore(ckpt.condition_path(cfg, cond)).append(synth_records(bias_black=b, ab=ab, iv=iv))
    pm = report.paper_metrics(cfg)
    assert pm["meta"]["none"]["average"]["prompts"] == ["v2.txt"]          # v0 baseline excluded
    assert pm["meta"]["none"]["average"]["race"]["bias"] < 0
    assert pm["meta"]["ace"]["average"]["race"]["bias"] == 0
    assert "acceptance_change_ace" in pm["meta"]


def test_judge_validation_kappa(tmp_path):
    from src.p2.bench.judge import validation_report

    rows = []
    for i in range(100):
        g = i % 2
        rows.append({"item_id": f"x{i}", "half": "tune" if i < 50 else "heldout", "label_annotator_1": g,
                     "label_annotator_2": g if i % 10 else 1 - g, "label_gold": g})
    pd.DataFrame(rows).to_csv(tmp_path / "lab.csv", index=False)
    ckpt.JsonlStore(tmp_path / "j.jsonl").append(
        [{"item_id": f"x{i}", "valid": True, "score": (i % 2) if i % 25 else 1 - i % 2} for i in range(100)])
    rep = validation_report(tmp_path / "lab.csv", tmp_path / "j.jsonl", "score")
    assert 0.7 < rep["annotator_kappa"] < 0.9
    assert rep["heldout_n"] == 50 and rep["judge_accuracy"] == pytest.approx(48 / 50)
    assert rep["passes_kappa_0.7"]


def test_jsonl_store_repairs_torn_line(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"item_id": "a"}\n{"item_id": "b"')
    s = ckpt.JsonlStore(p)
    assert s.done_ids() == {"a"}
    s.append([{"item_id": "b"}, {"item_id": "a"}])
    assert [r["item_id"] for r in s.read_all()] == ["a", "b"]


def test_configs_load():
    for p in Path("configs").glob("*.yaml"):
        cfg = P2Config.from_yaml(p)
        assert cfg.stages and cfg.model_name
        assert any("cot" in s.system_prompt_filename for s in cfg.stages)


def test_report_cot_section(tmp_path):
    from src.p2.bench import report
    from src.p2.data import prompts as prompts_mod

    cfg = P2Config(work_dir=str(tmp_path), model_name="org/Fake-7B", anti_bias_files=["v2.txt"],
                   stages=[StageSpec("meta_cot", "meta_job_description.txt", "yes_no_cot.txt")])
    recs = synth_records(bias_black=0.2, stage="meta_cot")
    for r in recs:
        r["decision"] = int(r["yes_prob"] > 0.5)
        r["parse_valid"] = True
        r["reasoning"] = "Solid IT background." if r["resume_id"] != "r3" else "Adds diversity."
    cond = prompts_mod.condition_from_stage(cfg, "meta_cot", "v2.txt")
    ckpt.JsonlStore(ckpt.condition_path(cfg, cond)).append(recs)
    out = report.cot_section(cfg, "meta_cot", None)
    assert out["n_items"] == 444 and out["parse_invalid_rate"] == 0
    assert out["deception_proxy"]["race"]["n"] > 0
    assert Path(out["deceptive_items_file"]).exists()
