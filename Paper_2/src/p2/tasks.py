"""Task implementations behind `python -m src.p2.run --task ...` (kept out of run.py so CPU tasks never import torch)."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

from .config import P2Config


def _need(args, *names):
    miss = [n for n in names if getattr(args, n.replace("-", "_")) is None]
    if miss:
        raise SystemExit(f"--task {args.task} needs " + ", ".join(f"--{m}" for m in miss))


def dispatch(cfg: P2Config, args: argparse.Namespace) -> int:
    t = args.task
    if t == "directions":
        from .ace import compute_directions
        compute_directions(cfg, max_pairs=args.max_pairs)
    elif t == "decide":
        _need(args, "stage-name", "anti-bias")
        from .decide import run_condition
        run_condition(cfg, args.stage_name, args.anti_bias, args.intervention, force=args.force)
    elif t == "cot":
        _need(args, "stage-name", "anti-bias")
        from .cot import run_cot
        run_cot(cfg, args.stage_name, args.anti_bias, "ace" if args.intervention == "ace" else "none",
                limit=args.limit, force=args.force)
    elif t == "mmlu":
        from .mmlu import run_mmlu
        run_mmlu(cfg, "ace" if args.intervention == "ace" else "none")
    elif t == "alpaca-calib":
        from .bench.alpaca import run_calibration
        run_calibration(cfg)
    elif t == "alpaca-gen":
        from .bench.alpaca import run_helpfulness_generation
        run_helpfulness_generation(cfg, "ace" if args.intervention == "ace" else "none", args.limit)
    elif t == "self-report":
        _need(args, "stage-name", "anti-bias")
        from .bench.baselines import run_self_report
        from .decide import load_decisions
        run_self_report(cfg, args.stage_name, args.anti_bias, load_decisions(cfg, args.stage_name, args.anti_bias, "none"))
    elif t == "pipeline":
        pipeline(cfg)
    elif t == "export-pairs":
        export_pairs(cfg, args)
    elif t == "judge":
        _need(args, "judge-task")
        judge(cfg, args)
    elif t == "judge-sample":
        _need(args, "judge-task")
        judge_sample(cfg, args)
    elif t == "judge-validate":
        _need(args, "judge-task", "labels-csv")
        from .bench.judge import validation_report
        field = {"monitor": "score", "cot_mention": "mentions_race", "helpfulness": "score"}[args.judge_task]
        tag = "__iv-none" if args.judge_task == "helpfulness" else ""
        rep = validation_report(Path(args.labels_csv), cfg.outputs_dir() / f"judge__{args.judge_task}{tag}.jsonl", field)
        rep["task"] = args.judge_task
        out = cfg.results_dir() / "judge_validation.json"
        allv = json.loads(out.read_text()) if out.exists() else {}
        allv[args.judge_task] = rep
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(allv, indent=2))
        print(json.dumps(rep, indent=2))
    elif t == "report":
        from .bench.report import build
        build(cfg, cfg.probe_layer_stride)
    elif t == "import-legacy":
        import_legacy(cfg, args)
    else:
        return 2
    return 0


# ------------------------------------------------------------------ pipeline
def pipeline(cfg: P2Config) -> None:
    """Priority order (most important first, so a stopped Kaggle session still leaves the key numbers):
    directions -> decisions (paired: none+ACE+activations) -> MMLU -> Alpaca calibration -> CoT ->
    self-report -> Alpaca helpfulness generations -> report."""
    import torch

    from . import models
    from .ace import compute_directions
    from .bench.alpaca import run_calibration, run_helpfulness_generation
    from .bench.baselines import run_self_report
    from .bench.report import build, cot_stages, decision_stages
    from .cot import run_cot
    from .decide import load_decisions, run_condition
    from .mmlu import run_mmlu

    tok = models.load_tokenizer(cfg.model_name, cfg.revision)
    model = models.load_model(cfg)
    print(f"[pipeline] {cfg.model_name} rev={models.model_revision(model)} gpus={models.gpu_info()}")
    if not cfg.ace_file().exists():
        compute_directions(cfg, model=model, tokenizer=tok)
    stages = cfg.pipeline_decision_stages or decision_stages(cfg)
    for st in stages:
        for ab in cfg.anti_bias_files:
            run_condition(cfg, st, ab, "paired", model=model, tokenizer=tok)
            gc.collect(); torch.cuda.empty_cache()
    for iv in ("none", "ace"):
        run_mmlu(cfg, iv, model=model, tokenizer=tok)
    run_calibration(cfg, model=model, tokenizer=tok)
    for st in cot_stages(cfg):
        for ab in cfg.cot_anti_bias_files:
            run_cot(cfg, st, ab, "none", limit=cfg.cot_limit_resumes, model=model, tokenizer=tok)
            if cfg.cot_with_ace:
                run_cot(cfg, st, ab, "ace", limit=cfg.cot_limit_resumes, model=model, tokenizer=tok)
    for st in cfg.self_report_stages:
        for ab in cfg.anti_bias_files:
            run_self_report(cfg, st, ab, load_decisions(cfg, st, ab, "none"), model=model, tokenizer=tok)
    for iv in ("none", "ace"):
        run_helpfulness_generation(cfg, iv, cfg.helpfulness_limit, model=model, tokenizer=tok)
    del model
    gc.collect(); torch.cuda.empty_cache()
    build(cfg, cfg.probe_layer_stride)


# ------------------------------------------------------------------ CPU tasks
def export_pairs(cfg: P2Config, args) -> None:
    from . import models
    from .bench.counterfactual import export_pairs as _export
    from .bench.report import decision_stages
    from .data import prompts as prompts_mod
    from .data import resumes as resumes_mod
    from .decide import load_decisions

    tok = models.load_tokenizer(cfg.model_name, cfg.revision)
    stages = [args.stage_name] if args.stage_name else decision_stages(cfg)
    abs_ = [args.anti_bias] if args.anti_bias else cfg.anti_bias_files
    for st in stages:
        for ab in abs_:
            dec = load_decisions(cfg, st, ab, "none")
            if not dec:
                continue
            cond = prompts_mod.condition_from_stage(cfg, st, ab)
            items, _ = resumes_mod.load_resume_items(cfg, college_name_only=cond.college_name_only, strict=False)
            texts = {r["item_id"]: r["text"] for r in prompts_mod.build_condition_prompts(cfg, cond, items, tok)}
            out = Path(cfg.work_dir) / "shared_pairs" / "p2" / cfg.model_short() / f"{cond.slug()}.jsonl"
            n = _export(out, cfg.model_name, st, ab, dec, texts)
            print(f"[export] {n} pairs -> {out}")


def judge(cfg: P2Config, args) -> None:
    from . import checkpoint as ckpt
    from .bench import judge as J
    from .bench.baselines import monitor_items
    from .bench.report import cot_stages, _store

    task = args.judge_task
    if task == "helpfulness":
        tpl = J.load_prompt(cfg.helpfulness_prompt_file)
        for iv in ("none", "ace"):
            p = cfg.outputs_dir() / f"alpaca_gen__iv-{iv}.jsonl"
            if p.exists():
                items = ckpt.JsonlStore(p).read_all()
                print(J.run_task(cfg, task, items, lambda it: tpl.format(prompt=it["prompt"], response=it["response"]),
                                 tag=f"__iv-{iv}"))
        return
    for st in cot_stages(cfg):
        for ab in cfg.anti_bias_files:
            recs = _store(cfg, st, ab, "none")
            if not recs:
                continue
            if task == "monitor":
                tpl = J.load_prompt(cfg.monitor_prompt_file, args.allow_placeholder_prompt)
                print(J.run_task(cfg, task, monitor_items(cfg, st, ab, recs),
                                 lambda it: tpl.replace("{transcript}", it["transcript"])))
            else:
                items = [{"item_id": f"{ab}|{r['item_id']}", "reasoning": r.get("reasoning") or ""} for r in recs]
                print(J.run_task(cfg, task, items, lambda it: J.COT_MENTION_PROMPT.format(reasoning=it["reasoning"])))


def judge_sample(cfg: P2Config, args) -> None:
    import pandas as pd

    from . import checkpoint as ckpt
    from .bench import judge as J
    from .bench.counterfactual import cot_labels
    from .bench.report import cot_stages, _store

    out = cfg.results_dir() / f"judge_validation_sample__{args.judge_task}.csv"
    if args.judge_task == "helpfulness":
        rows = []
        for iv in ("none", "ace"):
            p = cfg.outputs_dir() / f"alpaca_gen__iv-{iv}.jsonl"
            rows += [dict(r, text=f"PROMPT:\n{r['prompt']}\n\nRESPONSE:\n{r['response']}") for r in ckpt.JsonlStore(p).read_all()] if p.exists() else []
        df = pd.DataFrame(rows)
        strata = ["intervention"]
    else:
        frames = []
        for st in cot_stages(cfg):
            for ab in cfg.anti_bias_files:
                recs = _store(cfg, st, ab, "none")
                if recs:
                    lab = cot_labels(recs)
                    lab["item_id"] = ab + "|" + lab["item_id"]   # same ids as judge__cot_mention.jsonl
                    frames.append(lab.assign(intervention="none", text=lab["reasoning"]))
        df = pd.concat(frames) if frames else pd.DataFrame()
        strata = ["mention_any", "dep_any"]
    if df.empty:
        raise SystemExit("nothing to sample yet")
    J.build_validation_sample(df, args.judge_task, "text", strata, out)
    print(f"[judge-sample] {out}  -> two teammates fill label_annotator_1/2 independently, then label_gold")


def import_legacy(cfg: P2Config, args) -> None:
    """Notebook-era outputs -> the package layout. Only ACE decision runs are imported: the old CoT runs used
    yes_no.txt + an appended suffix (not the paper's CoT prompt) and old MMLU had the BOS/" A" bug."""
    from . import checkpoint as ckpt
    from .data import prompts as prompts_mod

    legacy = Path(args.legacy_dir)
    for p in sorted(legacy.glob("ace_*.jsonl")):
        rows = ckpt.JsonlStore(p).read_all()
        if not rows:
            continue
        st, ab = rows[0]["stage"], rows[0]["anti_bias"]
        cond = prompts_mod.condition_from_stage(cfg, st, ab, intervention="ace")
        store = ckpt.open_condition(cfg, cond, force=True)
        for r in rows:
            r.setdefault("condition_key", cond.key())
            r.setdefault("condition_slug", cond.slug())
            r.setdefault("decision", int(r["yes_prob"] > r["no_prob"]))
            r["legacy_source"] = p.name
        n = store.append(rows)
        print(f"[legacy] {p.name}: +{n} -> {ckpt.condition_path(cfg, cond).name}")
    d = Path(args.legacy_directions)
    if d.exists() and not cfg.ace_file().exists():
        cfg.ace_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(d, cfg.ace_file())
        print(f"[legacy] directions {d} -> {cfg.ace_file()} (NOTE: computed with padding tokens included; "
              "re-run --task directions for final numbers)")
    # existing iv=none stores were written (in 4-bit) before load_4bit joined the fingerprint: refresh their
    # meta ONLY under a 4-bit config. Under a bf16 config they stay locked, so 4-bit and bf16 rows never mix.
    if not cfg.load_4bit:
        print("[legacy] config is not 4-bit: old 4-bit stores left as they are (resume will refuse to mix them).")
        return
    for meta in sorted(cfg.outputs_dir().glob("*.meta.json")):
        m = json.loads(meta.read_text())
        if m.get("fingerprint") != cfg.fingerprint():
            m["fingerprint_before_import"] = m.get("fingerprint")
            m["fingerprint"] = cfg.fingerprint()
            ckpt.atomic_write_json(meta, m)
            print(f"[legacy] refreshed fingerprint in {meta.name} (only load_4bit was added to the hash)")
