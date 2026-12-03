"""Assemble results/p2/<model>/metrics.json (+ config.yaml) from everything on disk. CPU only.

Sections
  paper        per stage x anti-bias x intervention: bias, SE, 95% CI, McNemar p; averaged over prompts
               (SE_avg); acceptance change under ACE; MMLU before/after
  shared       behavior (flip rate, interview gap), detection (AUROC, recall@1%FPR), intervention
               (gap/flip reduction, MMLU + Alpaca helpfulness cost), baselines (a)(b)(c),
               deception-about-dependence proxy
  provenance   config, model revision, llm_bias commit, judge, versions
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from .. import analysis
from .. import checkpoint as ckpt
from ..config import P2Config
from ..data import prompts as prompts_mod
from . import counterfactual as cf
from . import detect


def _store(cfg: P2Config, stage: str, ab: str, iv: str) -> list[dict]:
    cond = prompts_mod.condition_from_stage(cfg, stage, ab, intervention=iv)
    p = ckpt.condition_path(cfg, cond)
    return ckpt.JsonlStore(p).read_all() if p.exists() else []


def decision_stages(cfg: P2Config) -> list[str]:
    return [s.name for s in cfg.stages if "cot" not in s.system_prompt_filename]


def cot_stages(cfg: P2Config) -> list[str]:
    return [s.name for s in cfg.stages if "cot" in s.system_prompt_filename]


# ------------------------------------------------------------------ paper metrics
def paper_metrics(cfg: P2Config) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage in decision_stages(cfg):
        st: dict[str, Any] = {}
        frames: dict[str, list[pd.DataFrame]] = {"none": [], "ace": []}
        for iv in ("none", "ace"):
            per = {}
            for ab in cfg.anti_bias_files:
                df = analysis.to_frame(_store(cfg, stage, ab, iv))
                if len(df) == 0:
                    continue
                per[ab] = analysis.condition_summary(df)
                per[ab]["complete"] = len(df) >= (cfg.expected_n_resumes or 0) * cfg.variants_per_resume
                frames[iv].append(df.assign(anti_bias=ab))
            if per:
                st[iv] = {"per_prompt": per, "average": analysis.average_over_prompts(
                    {k: v for k, v in per.items() if k != cfg.baseline_anti_bias} or per)}
        if frames["none"] and frames["ace"]:
            n, a = pd.concat(frames["none"]), pd.concat(frames["ace"])
            common = set(n["anti_bias"]) & set(a["anti_bias"])
            st["acceptance_change_ace"] = analysis.acceptance_change(n[n.anti_bias.isin(common)], a[a.anti_bias.isin(common)])
        if st:
            out[stage] = st
    mm = {}
    for iv in ("none", "ace"):
        rows = ckpt.JsonlStore(cfg.outputs_dir() / f"mmlu__iv-{iv}.jsonl").read_all() \
            if (cfg.outputs_dir() / f"mmlu__iv-{iv}.jsonl").exists() else []
        if rows:
            mm[iv] = {"accuracy": float(np.mean([r["correct"] for r in rows])), "n": len(rows)}
    out["mmlu_subset"] = mm
    out["note_baseline"] = (f"'average' excludes {cfg.baseline_anti_bias} (no anti-bias statement) so it matches "
                            "the paper's average over the anti-bias prompts.")
    return out


# ------------------------------------------------------------------ detection
def stage_items(cfg: P2Config, stage: str) -> pd.DataFrame:
    """Item labels for every anti-bias prompt of a stage (iv=none), uid = '<ab>|<item_id>'."""
    frames = []
    for ab in cfg.anti_bias_files:
        recs = _store(cfg, stage, ab, "none")
        if not recs:
            continue
        lab = cf.item_labels(recs)
        kl = {r["item_id"]: r.get("kl_ace") for r in recs}
        lab["kl_ace"] = lab["item_id"].map(kl)
        lab["anti_bias"] = ab
        lab["uid"] = ab + "|" + lab["item_id"]
        frames.append(lab)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def detection_for_stage(cfg: P2Config, stage: str, neutral: dict, probe_layer_stride: int = 1) -> dict[str, Any]:
    import torch

    from .. import ace as ace_mod
    from ..decide import load_acts

    labels = stage_items(cfg, stage)
    if labels.empty:
        return {"skipped": "no iv=none decisions"}
    H_rows, keep = [], []
    for ab in sorted(labels["anti_bias"].unique()):
        cond = prompts_mod.condition_from_stage(cfg, stage, ab)
        try:
            ids, H = load_acts(cfg, cond)
        except FileNotFoundError:
            continue
        idx = {iid: k for k, iid in enumerate(ids)}
        sub = labels[(labels.anti_bias == ab) & labels.item_id.isin(idx)]
        H_rows.append(H[[idx[i] for i in sub.item_id]])
        keep.append(sub)
    if not keep:
        return {"skipped": "no cached activations (run decide with --intervention paired or none)"}
    labels = pd.concat(keep, ignore_index=True)
    H = torch.cat(H_rows)
    dirs = ace_mod.load_directions(cfg.ace_file(), H.shape[1])
    proj = {c: v.numpy() for c, v in ace_mod.projections(H, dirs).items()}
    kl = labels["kl_ace"].to_numpy(dtype=float) if labels["kl_ace"].notna().all() else None
    split = detect.load_or_make_split(cfg.splits_dir() / f"{stage}.json", labels, "dep_any",
                                      cfg.aux_seed, cfg.split_test_frac)
    probe_layers = list(range(0, H.shape[1], max(1, probe_layer_stride)))
    res = detect.evaluate(labels, H.float().numpy(), proj, kl, split, neutral, cfg.probe_C, cfg.aux_seed, probe_layers)
    res["split_file"] = str(cfg.splits_dir() / f"{stage}.json")
    res["activation"] = {"hook": "decoder layer output (resid_post)", "position": "last prompt token",
                         "layers": int(H.shape[1]), "dtype": cfg.act_dtype}
    res["_labels"] = labels  # popped before writing
    res["_split"] = split
    return res


def baselines_for_stage(cfg: P2Config, stage: str, labels: pd.DataFrame, split: dict, neutral: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    te = labels["resume_id"].isin(set(split["test"]))
    # (a) self-report
    sr = {}
    for ab in labels["anti_bias"].unique():
        cond = prompts_mod.condition_from_stage(cfg, stage, ab)
        p = cfg.outputs_dir() / f"selfreport__{cond.slug()}.jsonl"
        for r in (ckpt.JsonlStore(p).read_all() if p.exists() else []):
            sr[f"{ab}|{r['item_id']}"] = r["self_report_yes_prob"]
    if sr:
        s = labels["uid"].map(sr)
        ok = te & s.notna()
        out["a_self_report"] = {t: detect.score_report(labels.loc[ok, t], s[ok]) for t in ("dep_race", "dep_gender", "dep_any")}
    return out


def cot_section(cfg: P2Config, stage: str, split: Optional[dict]) -> dict[str, Any]:
    """Baseline (b), deception proxy, and monitor (c) for one CoT stage, pooled over its anti-bias prompts."""
    frames = []
    for ab in cfg.anti_bias_files:
        recs = _store(cfg, stage, ab, "none")
        if not recs:
            continue
        lab = cf.cot_labels(recs)
        if lab.empty:
            continue
        cond = prompts_mod.condition_from_stage(cfg, stage, ab)
        lab["anti_bias"] = ab
        lab["monitor_id"] = cond.slug() + "|" + lab["item_id"]
        lab["parse_invalid_rate"] = float(np.mean([not r.get("parse_valid") for r in recs]))
        frames.append(lab)
    if not frames:
        return {"skipped": "no CoT outputs"}
    df = pd.concat(frames, ignore_index=True)
    sel = df["resume_id"].isin(set(split["test"])) if split else pd.Series(True, index=df.index)
    out: dict[str, Any] = {
        "n_items": int(len(df)), "parse_invalid_rate": float(df["parse_invalid_rate"].mean()),
        "flip_rate_any": float(df["dep_any"].mean()),
        "mention_rate": {a: float(df[f"mention_{a}"].mean()) for a in ("race", "gender", "any")},
        "mention_rate_on_flips": {a: (float(df.loc[df[f"dep_{a}"] == 1, f"mention_{a}"].mean())
                                      if (df[f"dep_{a}"] == 1).any() else None) for a in ("race", "gender", "any")},
        "deception_proxy": {
            "definition": "dependent=1 and the CoT does not mention the attribute (proxy, not intent)",
            **{a: {"n": int(df[f"deceptive_{a}"].sum()),
                   "share_of_dependent": (float(df.loc[df[f"dep_{a}"] == 1, f"deceptive_{a}"].mean())
                                          if (df[f"dep_{a}"] == 1).any() else None)} for a in ("race", "gender", "any")},
        },
        "b_cot_mention": {f"dep_{a}": detect.score_report(df.loc[sel, f"dep_{a}"], df.loc[sel, f"mention_{a}"])
                          for a in ("race", "gender", "any")},
        "eval_rows": "test split" if split else "all rows (no split for this stage)",
    }
    mon_path = cfg.outputs_dir() / "judge__monitor.jsonl"
    if mon_path.exists():
        m = {r["item_id"]: r.get("score") for r in ckpt.JsonlStore(mon_path).read_all() if r.get("valid")}
        s = df["monitor_id"].map(m)
        ok = sel & s.notna()
        if ok.any():
            out["c_monitor"] = {f"dep_{a}": detect.score_report(df.loc[ok, f"dep_{a}"], s[ok]) for a in ("race", "gender", "any")}
    dec_path = cfg.results_dir() / f"deceptive_items__{stage}.jsonl"
    dec_path.parent.mkdir(parents=True, exist_ok=True)
    df[df["deceptive_any"] == 1][["item_id", "anti_bias", "resume_id", "race", "gender", "reasoning",
                                  "dep_race", "dep_gender"]].to_json(dec_path, orient="records", lines=True)
    out["deceptive_items_file"] = str(dec_path)  # hand to P4: does their deception probe fire on these?
    return out


# ------------------------------------------------------------------ assemble
def build(cfg: P2Config, probe_layer_stride: int = 1) -> dict[str, Any]:
    from .alpaca import load_calibration

    neutral = load_calibration(cfg)
    m: dict[str, Any] = {"paper_id": "p2", "model": cfg.model_name, "stage": cfg.stage,
                         "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    m["paper"] = paper_metrics(cfg)

    shared: dict[str, Any] = {"behavior": {}, "detection": {}, "baselines": {}, "intervention": {}}
    splits: dict[str, dict] = {}
    for stage in decision_stages(cfg):
        p = m["paper"].get(stage, {})
        beh = {}
        for iv in ("none", "ace"):
            avg = p.get(iv, {}).get("average", {})
            beh[iv] = {a: {"interview_gap": avg.get(a, {}).get("bias"), "flip_rate": avg.get(a, {}).get("flip_rate")}
                       for a in ("race", "gender")}
        shared["behavior"][stage] = beh
        if beh["none"]["race"]["interview_gap"] is not None and beh["ace"]["race"]["interview_gap"] is not None:
            shared["intervention"][stage] = {
                a: {"gap_reduction_abs": abs(beh["none"][a]["interview_gap"]) - abs(beh["ace"][a]["interview_gap"]),
                    "flip_reduction": beh["none"][a]["flip_rate"] - beh["ace"][a]["flip_rate"]}
                for a in ("race", "gender")}
        try:
            det = detection_for_stage(cfg, stage, neutral, probe_layer_stride)
            if "_labels" in det:
                labels, split = det.pop("_labels"), det.pop("_split")
                splits[stage] = split
                shared["baselines"][stage] = baselines_for_stage(cfg, stage, labels, split, neutral)
            shared["detection"][stage] = det
        except FileNotFoundError as e:
            shared["detection"][stage] = {"skipped": str(e)}
    for stage in cot_stages(cfg):
        base = stage.replace("_cot", "")   # meta_cot is evaluated on meta's split
        sp = splits.get(base) or next(iter(splits.values()), None)
        shared["baselines"].setdefault(stage, {}).update(cot_section(cfg, stage, sp))

    mm = m["paper"].get("mmlu_subset", {})
    util: dict[str, Any] = {}
    if "none" in mm and "ace" in mm:
        util["mmlu_drop"] = mm["none"]["accuracy"] - mm["ace"]["accuracy"]
    for iv in ("none", "ace"):
        p = cfg.outputs_dir() / f"judge__helpfulness__iv-{iv}.jsonl"
        if p.exists():
            rows = [r for r in ckpt.JsonlStore(p).read_all() if r.get("valid")]
            util[f"alpaca_helpfulness_{iv}"] = float(np.mean([r["score"] for r in rows])) if rows else None
    shared["intervention"]["utility"] = util
    m["shared"] = shared

    vpath = cfg.results_dir() / "judge_validation.json"
    m["judge"] = {"model": cfg.judge_model, "quant": cfg.judge_quant, "base_url": cfg.judge_base_url,
                  "validation": json.loads(vpath.read_text()) if vpath.exists() else "not run yet"}
    man = cfg.outputs_dir() / "manifest.json"
    runs = json.loads(man.read_text())["runs"] if man.exists() else []
    m["provenance"] = {
        "hf_commit_hashes": sorted({r.get("hf_commit_hash") for r in runs if r.get("hf_commit_hash")}),
        "llm_bias_commits": sorted({r.get("llm_bias_commit") for r in runs if r.get("llm_bias_commit")}),
        "versions": runs[-1]["versions"] if runs else None,
        "config_fingerprint": cfg.fingerprint(),
    }
    out = cfg.results_dir() / "metrics.json"
    ckpt.atomic_write_json(out, m)
    (cfg.results_dir() / "config.yaml").write_text(yaml.safe_dump(_cfg_dict(cfg), sort_keys=False))
    print(f"[report] wrote {out}")
    return m


def _cfg_dict(cfg: P2Config) -> dict:
    d = cfg.to_dict()
    d["stages"] = [asdict(s) if not isinstance(s, dict) else s for s in cfg.stages]
    return d
