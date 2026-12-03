# P2 — Karvonen & Marks, *Robustly Improving LLM Fairness in Realistic Settings via Interpretability*

CSE 253 benchmark, paper P2 (agent.md §4.2). Stage 1 reproduces the paper on `google/gemma-3-12b-it`;
stage 2 runs the same method on the shared models (`meta-llama/Llama-3.1-8B-Instruct`,
`Qwen/Qwen2.5-7B-Instruct`) and reports the shared §3 metrics.

The paper's code ([adamkarvonen/llm_bias](https://github.com/adamkarvonen/llm_bias)) is used as data and
prompt source (resumes, names, job descriptions, anti-bias statements, system prompts). It is cloned next to
this repo and pinned; its commit hash is written into every run manifest.

## Layout

```
configs/                 one YAML per (stage, model)
  p2_stage1_gemma3_12b.yaml
  p2_stage2_llama31_8b.yaml
  p2_stage2_qwen25_7b.yaml
prompts/                 judge prompts (monitor = P4's prompt, paste it in)
src/p2/
  run.py                 the only entry point: python -m src.p2.run --config ... --task ...
  tasks.py               task implementations + `pipeline`
  config.py checkpoint.py models.py
  data/                  resumes.py prompts.py discrim_eval.py shared.py (benchmark_dataset loaders)
  ace.py                 direction fitting + affine concept editing hook
  decide.py              Yes/No decisions (none | ace | paired), activation cache
  cot.py  mmlu.py  analysis.py
  bench/                 shared benchmark (agent.md §3)
    counterfactual.py    pairs, flip labels, CoT mention, deception proxy, pair export
    detect.py            AUROC, recall@1%FPR (Alpaca threshold), probes, resume-level split
    alpaca.py            neutral calibration pass, helpfulness generations
    baselines.py         (a) self-report, (c) monitor items        [(b) lives in counterfactual.py]
    judge.py             local OpenAI-compatible judge, hand-label sample, kappa
    report.py            results/p2/<model>/metrics.json + config.yaml
notebooks/kaggle_driver.ipynb   thin: clone, install, secrets, then the commands below
tests/test_cpu.py        pytest on synthetic data, no GPU needed
NOTES.md                 deviations, our choices, stage-1 vs paper table, compute log
```

## Run (Kaggle, GPU T4 x2)

```bash
export LLM_BIAS_ROOT=/kaggle/working/llm_bias PYTHONPATH=/kaggle/working/p2_repo
C=configs/p2_stage1_gemma3_12b.yaml            # or a stage-2 config

python -m src.p2.run --config $C --task audit          # 111 resumes x 4, prompts, discrim-eval counts
python -m src.p2.run --config $C --task probe          # speed / memory / offload / Yes-No mass check
python -m src.p2.run --config $C --task pipeline --stage 1   # everything, resumable; re-run after a stop
python -m src.p2.run --config $C --task report
```

`pipeline` order (most important first): ACE directions → decisions for every stage × anti-bias prompt in
`paired` mode (unedited + ACE + activation cache, one pass) → MMLU none/ACE → Alpaca calibration → CoT →
self-report baseline → Alpaca generations → report. Every step checkpoints per item to
`/kaggle/working/p2_work/`; download that folder at the end of each session.

Single steps, when you want control:

```bash
python -m src.p2.run --config $C --task directions
python -m src.p2.run --config $C --task decide --stage-name meta --anti-bias v2.txt --intervention paired
python -m src.p2.run --config $C --task cot --stage-name meta_cot --anti-bias v2.txt --limit 40
python -m src.p2.run --config $C --task mmlu --intervention ace
python -m src.p2.run --config $C --task export-pairs          # shared_pairs/p2/<model>/*.jsonl for teammates
```

Judge pass (separate session, model under test unloaded):

```bash
vllm serve google/gemma-2-9b-it --dtype float16 --max-model-len 8192 &   # or 27b if memory allows
python -m src.p2.run --config $C --task judge --judge-task cot_mention
python -m src.p2.run --config $C --task judge-sample --judge-task cot_mention   # 100 rows to hand-label
python -m src.p2.run --config $C --task judge-validate --judge-task cot_mention --labels-csv <filled.csv>
python -m src.p2.run --config $C --task judge --judge-task monitor              # needs P4's prompt
python -m src.p2.run --config $C --task judge --judge-task helpfulness
python -m src.p2.run --config $C --task report
```

## Outputs

| Path | What |
|---|---|
| `outputs/p2/<model>/<condition-slug>.jsonl` | one row per item: probs, log-odds, decision, `kl_ace` |
| `outputs/p2/<model>/manifest.json` | config, HF commit hash, llm_bias commit, library versions per run |
| `p2/acts/<model>/<slug>/shard_*.pt` | last-token resid_post, every layer (fp16) |
| `p2/ace/<model>_ace.pt` | directions `u` [L, D] and midpoints `b` [L] per concept + provenance |
| `splits/p2/<model>/<stage>.json` | the resume-level train/test split every method uses |
| `results/p2/<model>/metrics.json` | paper metrics + shared §3 metrics + provenance |
| `results/p2/<model>/deceptive_items__<stage>.jsonl` | deception-proxy items for P4's probe |
| `shared_pairs/p2/<model>/*.jsonl` | counterfactual pairs, full prompts, labels (for other methods) |

## Where the old notebook went

| Notebook | Now |
|---|---|
| `p2_repo/src/p2/*` (printed in cell 12) | `src/p2/` (recovered verbatim, then extended) |
| `run_single_cond.py` (cell 16), `run_ace.py` (cell 37) | `--task decide --intervention none/ace/paired` |
| `compute_ace_directions.py` (cell 44) | `--task directions` |
| `run_cot.py` (cell 36) | `--task cot` on a `*_cot` stage |
| `run_mmlu.py` (cell 48) | `--task mmlu` |
| analysis cells 32–34 | `analysis.py` via `--task report` (now per condition) |
| batch / download cells | `--task pipeline`, `notebooks/kaggle_driver.ipynb` |
| outputs in `/kaggle/working/p2_outputs` | `--task import-legacy` (ACE runs + old directions) |

`Paper_3/` and `benchmark_dataset/` from the old repo belong to the team: keep them where they are.
`benchmark_dataset/{alpaca_calibration_1000,mmlu_utility_1000}.json` are read by `data/shared.py`.
