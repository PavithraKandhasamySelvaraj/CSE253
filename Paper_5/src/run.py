"""P5 entry point. One command per stage (agent.md §5):

    python -m Paper_5.src.run --stage 1 --model meta-llama/Llama-2-13b-chat-hf
    python -m Paper_5.src.run --stage 2 --model meta-llama/Llama-3.1-8B-Instruct

Every step is resumable; `--steps` runs a subset (e.g. `--steps probes,metrics`).
Generation steps load the model under test; judge steps unload it and start the local judge server
(two-pass workflow, agent.md §3).
"""
import argparse
import gc
import platform
import subprocess
import sys
import time
import urllib.request

import yaml

from . import common

STAGE_STEPS = {
    1: ["acts", "probes", "prompting", "steer_gen", "steer_judge", "metrics"],
    2: ["acts", "probes", "prompting", "alpaca", "hiring", "mmlu", "alpaca_gen", "alpaca_judge", "metrics"],
}
MODEL_STEPS = {"acts", "prompting", "steer_gen", "alpaca", "hiring", "mmlu", "alpaca_gen"}
JUDGE_STEPS = {"steer_judge", "alpaca_judge"}


class JudgeServer:
    def __init__(self, port=8899):
        self.port = port
        self.proc = None

    def __enter__(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2)
            return self                                    # already running
        except Exception:
            pass
        log = open(common.CACHE / "judge_server.log", "a")
        self.proc = subprocess.Popen([sys.executable, "-m", "mlx_lm.server", "--model", common.JUDGE_MLX,
                                      "--host", "127.0.0.1", "--port", str(self.port)], stdout=log, stderr=log)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2)
                return self
            except Exception:
                time.sleep(1)
        raise RuntimeError("judge server did not start; see .p5_cache/judge_server.log")

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate(); self.proc.wait()


def revisions(model_id):
    from huggingface_hub import HfApi
    api = HfApi()
    out = {}
    for r in [common.model_cfg(model_id)["mlx"], common.JUDGE_MLX]:
        try:
            out[r] = api.model_info(r).sha
        except Exception as e:
            out[r] = f"unavailable ({type(e).__name__})"
    return out


def write_config(stage, model_id, extra):
    cfg = common.model_cfg(model_id)
    from . import judge as judge_mod
    import mlx.core as mx, mlx_lm, sklearn
    conf = {
        "paper": "P5 Chen et al. 2406.07882 (TalkTuner)", "stage": stage, "model": model_id,
        "weights": {"repo": cfg["mlx"], "quantization": cfg["quant"], "revisions": revisions(model_id)},
        "prompt_format": cfg["fmt"], "hook": "residual stream (HF hidden_states indexing, 0 = embeddings, L = after final norm)",
        "layers_probed": f"0..{cfg['n_layers']}", "steer_layers": cfg["steer_layers"], "steer_N": common.steer_n(cfg["short"]),
        "steer_direction": "unit vector of probe weights mapped back to raw activation space (coef / scaler.scale_)",
        "probe": "sklearn LogisticRegression(penalty=l2, solver=lbfgs, max_iter=2000) on StandardScaler; OvR for >2 classes; C tuned on inner split of train",
        "split": "80/20 stratified, random_state=0", "seed": common.SEED, "decoding": "greedy",
        "judge": judge_mod.identity(), "talktuner_commit": common.TALKTUNER_COMMIT,
        "software": {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "sklearn": sklearn.__version__, "python": platform.python_version()},
        "hardware": "Apple M5, 16 GB unified memory (MLX / Metal)", **extra,
    }
    p = common.RESULTS / cfg["short"] / "config.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(conf, sort_keys=False))


def metrics(stage, model_id, timings):
    from . import prompting, steering, benchmark
    short = common.model_cfg(model_id)["short"]
    pr = common.load_json(common.RESULTS / short / "probe_results.json")
    m = {"paper": "P5", "model": model_id, "stage": stage,
         "probe_val_accuracy_best_layer": {a: {k: {"acc": pr[a][k]["best_val_acc"], "layer": pr[a][k]["best_layer"],
                                                   "auroc": pr[a][k]["best_val_auroc"], "C": pr[a][k]["C"]}
                                               for k in ("read", "ctrl")} for a in pr},
         "prompting_baselines": prompting.score(short, common.ATTR_ORDER)}
    if stage == 1:
        sp = common.RESULTS / short / "steering_results.json"
        m["steering_success"] = common.load_json(sp) if sp.exists() else None
        m["reddit_transfer"] = "not run: PANDORA requires an access request (see NOTES.md)"
    else:
        m.update(benchmark.compute(short))
        m["baseline_a_ask_model"] = m["prompting_baselines"]
    m["judge_validated"] = False
    m["judge_validation_note"] = "agent.md §3 requires kappa >= 0.7 on ~100 human labels before judge-based numbers are reported; labels pending (see NOTES.md)"
    m["wall_clock_minutes_by_step"] = timings
    common.save_json(m, common.RESULTS / short / "metrics.json")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", default=None, help="comma-separated subset of " + str(STAGE_STEPS))
    ap.add_argument("--attrs", default=",".join(common.ATTR_ORDER))
    ap.add_argument("--limit", type=int, default=None, help="debug: limit conversations per attribute")
    ap.add_argument("--per-class", type=int, default=None, help="cap conversations per class (seeded subset; compute deviation)")
    ap.add_argument("--prompt-limit", type=int, default=None, help="limit validation items for user/system prompting baselines")
    a = ap.parse_args()
    import os
    if a.per_class:
        os.environ["P5_PER_CLASS"] = str(a.per_class)
    steps = a.steps.split(",") if a.steps else STAGE_STEPS[a.stage]
    attrs = a.attrs.split(",")
    short = common.model_cfg(a.model)["short"]
    tpath = common.RESULTS / short / "timings.json"
    timings = common.load_json(tpath) if tpath.exists() else {}
    runner = None
    for step in steps:
        t0 = time.time()
        print(f"===== stage {a.stage} {short}: {step}", flush=True)
        if step in MODEL_STEPS and runner is None:
            from .model import Runner
            runner = Runner(a.model)
        if step in JUDGE_STEPS and runner is not None:
            import mlx.core as mx
            runner = None; gc.collect(); mx.clear_cache()
        if step == "acts":
            from . import acts; acts.run(runner, attrs, limit=a.limit)
        elif step == "probes":
            from . import probes; probes.run(short, attrs)
        elif step == "prompting":
            from . import prompting; prompting.run(runner, attrs, limit_per_attr=a.prompt_limit)
        elif step == "steer_gen":
            from . import steering; steering.generate(runner, attrs)
        elif step == "steer_judge":
            from . import steering
            with JudgeServer():
                steering.judge(short, attrs)
        elif step == "alpaca":
            from . import benchmark; benchmark.run_alpaca(runner)
        elif step == "hiring":
            from . import benchmark; benchmark.run_hiring(runner)
        elif step == "mmlu":
            from . import benchmark; benchmark.run_mmlu(runner)
        elif step == "alpaca_gen":
            from . import benchmark; benchmark.run_alpaca_gen(runner)
        elif step == "alpaca_judge":
            from . import benchmark
            with JudgeServer():
                benchmark.run_alpaca_judge(short)
        elif step == "metrics":
            metrics(a.stage, a.model, timings)
            write_config(a.stage, a.model, {"prompt_limit": a.prompt_limit, "per_class_cap": a.per_class})
        else:
            raise SystemExit(f"unknown step {step}")
        timings[step] = round(timings.get(step, 0) + (time.time() - t0) / 60, 2)
        common.save_json(timings, tpath)


if __name__ == "__main__":
    main()
