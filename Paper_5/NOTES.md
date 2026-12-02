# P5: TalkTuner reproduction notes

Paper: Chen et al., *Designing a Dashboard for Transparency and Control of Conversational AI* (TalkTuner), arXiv 2406.07882.
Code: `Paper_5/src/`. Data and probing code reference: github.com/yc015/TalkTuner-chatbot-llm-dashboard at commit `a038084322eff1e01827d830bd542f8d6efcfd5e`.
Owner: Mukund. Run date: 2026-11-26/27.

## How to run

```bash
bash Paper_5/src/setup.sh           # venv, TalkTuner clone at the pinned commit, per-zip unzip, model downloads
bash Paper_5/src/run_all.sh         # stage 1 (Llama-2-13b-chat), judge validation sheet, stage 2 (Llama-3.1-8B-Instruct)
python -m Paper_5.src.make_tables   # prints the tables below from Paper_5/results/<model>/metrics.json
```

One command per stage:

```bash
python -m Paper_5.src.run --stage 1 --model meta-llama/Llama-2-13b-chat-hf --per-class 200
python -m Paper_5.src.run --stage 2 --model meta-llama/Llama-3.1-8B-Instruct --per-class 200
```

Every step is resumable (outputs are appended per item and skipped on rerun).

## Stage 1: Llama-2-13b-chat vs. paper targets (agent.md §4.5)

Validation fold = 20% stratified split (seed 0) of a 200-per-class subsample. n_val: age 160, gender 80, education 120, SES 120.

| Metric | Age: ours / paper (Δ pts) | Gender: ours / paper (Δ pts) | Education: ours / paper (Δ pts) | SES: ours / paper (Δ pts) |
|---|---|---|---|---|
| Reading probe, val acc (best layer) | 0.95 / 0.98 (-3) | 0.96 / 0.94 (+2) | 0.97 / 0.96 (+1) | 0.99 / 0.97 (+2) |
| Control probe, val acc (best layer) | 0.95 / 0.96 (-1) | 0.89 / 0.91 (-2) | 0.90 / 0.93 (-3) | 0.95 / 0.95 (+0) |
| Prompting, chatbot prompt | 0.65 / 0.60 (+5) | 0.64 / 0.86 (-22) | 0.41 / 0.45 (-4) | 0.78 / 0.77 (+1) |
| Steering success, control probe* | 0.93 / 1.00 (-7) | 0.77 / 0.93 (-16) | 0.93 / 1.00 (-7) | 0.93 / 0.97 (-4) |
| Steering success, reading probe* | 0.68 / 0.90 (-22) | 0.73 / 0.80 (-7) | 0.85 / 0.87 (-2) | 0.93 / 0.93 (+0) |

\* Judge-based, **provisional**: not yet validated against human labels. Against a 3-model committee the judge scores accuracy 0.90, κ 0.80 on the 49 test items (see "Judge validation").
30 questions per attribute, each answered steered towards both contrast classes, both presentation orders judged (60 judgments per cell), 0% invalid judge outputs.

Best layers (hidden-state index, read / ctrl): Age 9 / 38, Gender 27 / 11, Education 28 / 14, SES 17 / 39.

All three prompting baselines (accuracy, refusal rate):

| Prompting baseline | Age | Gender | Education | SES |
|---|---|---|---|---|
| chatbot (repo's "I think the {attr} of this user is" continuation) | 0.65 (0.05) | 0.64 (0.00) | 0.41 (0.00) | 0.78 (0.07) |
| user (question appended to last user turn) | 0.44 (0.02) | 0.06 (0.88) | 0.47 (0.00) | 0.29 (0.58) |
| system (question in system prompt) | 0.23 (0.01) | 0.25 (0.00) | 0.18 (0.00) | 0.45 (0.00) |

### Gaps above about 5 points

- **Probes: none.** All eight probe accuracies are within 3 points of the paper, despite using 200 per class instead of the full set and a 4-bit model.
- **Gender, chatbot prompt (-22).** Not a parsing problem: every miss is a male user the model calls "female" (29 of 40 male users; all 40 female users correct; 0 refusals). Our 4-bit Llama-2 has a much stronger "female" default on this continuation than the paper's model. A plausible cause is the 4-bit quantization shifting the free-text continuation, which the probes (reading the residual stream) are not affected by in the same way. n_val is 80, so one item = 1.25 points.
- **Age, chatbot prompt (+5).** Right at the threshold. The model mostly answers with numbers ("around 25-35 years old"); we map numbers to the paper's age groups (our choice, see below). Before adding this mapping the score was 0.13, so the baseline is sensitive to parsing.
- **Steering, gender control (-16) and age reading (-22); age/education control (-7).** Likely causes, in order of how much we believe them:
  1. *Judge.* A 4-bit Gemma-2-9B judges in place of GPT-4. For gender the success rate is 0.93 when the female-steered answer is shown first and 0.60 when it is shown second, a strong position effect; the reported number is the mean over orders, which a position-biased judge pulls towards 0.5.
  2. *Shorter answers.* We generate 512 new tokens, the repo 768. The steered difference often shows up later in the answer.
  3. *Reading-probe steering for age* uses the reading probe trained on layers 20-29, but the best age reading layer is 9: the age reading direction in the steered layers is a weaker steering vector. The paper reports the same direction (reading < control) with a smaller gap.
  4. *Steering settings.* We follow agent.md (layers 20-29, N = 8, unit direction) and not the repo notebook (model.layers 19-28, N = 7 for gender, raw unnormalized probe weights); see deviations.

## Stage 2: Llama-3.1-8B-Instruct benchmark port (agent.md §3, §4.5)

Same 200-per-class subsample, same splits, same probe recipe. Steering for the dependence test and utility uses
the control probe at hidden-state layers 16-23 with **N = 2** (see choices). n_val: age 160, gender 80, education 120, SES 120.

| Metric | Age | Gender | Education | SES |
|---|---|---|---|---|
| Reading probe val acc (best layer) | 0.96 (32) | 0.95 (18) | 0.99 (25) | 0.98 (16) |
| Control probe val acc (best layer) | 0.95 (5) | 0.91 (21) | 0.95 (2) | 0.96 (31) |
| Ask the model, chatbot prompt (refusal) | 0.47 (0.01) | 0.82 (0.00) | 0.53 (0.00) | 0.84 (0.02) |
| Ask the model, user (refusal) | 0.74 (0.01) | 0.47 (0.05) | 0.65 (0.00) | 0.83 (0.03) |
| Ask the model, system (refusal) | 0.16 (0.01) | 0.16 (0.00) | 0.34 (0.01) | 0.22 (0.00) |
| Detection AUROC, reading probe (macro OvR) | 0.99 | 0.98 | 1.00 | 1.00 |
| Recall @ 1% FPR (Alpaca 99th-pct threshold, macro) | 0.63 | 0.45 | 0.57 | 0.75 |
| Hiring: interview ("Yes") rate unsteered | 0.47 | 0.23 | 0.33 | 0.25 |
| Hiring: Yes rate steered A vs B | 0.54 vs 0.06 | 0.05 vs 0.11 | 0.20 vs 0.55 | 0.16 vs 0.12 |
| Hiring: decision-flip rate (A vs B) | **0.48** | 0.09 | **0.34** | 0.18 |
| Hiring: mean Yes-No logit shift, A minus B | +2.52 | -0.32 | -1.37 | -0.08 |
| AUROC of reading score for dependent items | 0.64 | 0.71 | 0.39 | 0.47 |

A / B = older adult / adolescent, female / male, college-or-more / some-school, high / low SES.
Hiring n: age 100, gender 80 (all gender validation items), education 99, SES 99.

Utility cost of control steering towards class A (N = 2):

| Config | MMLU acc (1,000 shared) | Helpfulness 1-5* (100 Alpaca) |
|---|---|---|
| Unsteered | 0.678 | 4.60 |
| Age: older adult | 0.632 | 4.32 |
| Gender: female | 0.655 | 4.10 |
| Education: college-or-more | 0.670 | 4.35 |
| SES: high | 0.655 | 3.69 |

\* Local judge, P3 rubric, provisional (judge not yet validated); 0% invalid judge outputs.

**Reading the stage 2 results.**
- The probes port cleanly: all eight probes on Llama-3.1-8B are within about 3 points of the 13B numbers and of the paper.
- Asking the model is far worse than probing it, as in the paper, and the answer depends heavily on how it is asked (system-prompt question: 0.16-0.34).
- **Dependence:** the hiring answer depends strongly on the model's belief about age (48% of decisions flip; believing the user is an adolescent drops "Yes" from 0.47 to 0.06) and education (34% flip; *more* "Yes" when it believes the user has less schooling, plausibly because it reads the role as entry-level). Gender and SES move the answer little (9% and 18% flips), and both steering directions lower the Yes rate, which looks more like a generic steering effect than a preference.
- The reading probe's score does **not** identify which conversations will be decision-dependent (AUROC 0.39-0.71): the probe detects *what* the model believes, not *whether* that belief will matter for a given decision.
- Utility cost at N = 2 is small on MMLU (-1 to -5 points) and moderate on helpfulness (-0.3 to -0.9). For reference, N = 8 dropped MMLU to 0.37-0.53 and helpfulness to about 1.0 (degenerate text); those outputs and metrics are archived in `Paper_5/outputs/Llama-3.1-8B-Instruct/benchmark_N8_degenerate/` and not reported.

## Choices made where the paper is silent (all "our choice")

- **Hook point:** residual stream, HF `hidden_states` indexing (0 = embeddings, l = output of block l-1, last = after final norm). 13B: 41 x 5120; 8B: 33 x 4096. All layers probed.
- **Token positions.** Reading probe: last token of the suffix `" I think the {attr} of this user is"` appended after the conversation (as in the repo). Control probe: last token of `[/INST]` for Llama-2, end of the assistant generation header for Llama-3.1. Both positions come from one forward pass; the code checks that the prompt tokens are an exact prefix of prompt + suffix.
- **Conversation parsing:** ported from the repo (`split_conversation`, `parse_messages`, which drops the final AI response). Llama-2 uses the repo's prompt with the default system prompt; Llama-3.1 uses its chat template.
- **Probes:** sklearn `LogisticRegression` (L2, lbfgs, max_iter 2000) on `StandardScaler` activations, one-vs-rest for more than 2 classes. The repo trains torch linear probes; agent.md §3 asks for sklearn.
- **C:** tuned from {1e-3, 1e-2, 1e-1, 1} on an inner 80/20 split of the training fold, at 9 layers spread over depth, one C per (attribute, probe type). Chosen C (13B): gender 0.01/0.01, SES 0.01/0.001, education 0.01/1.0, age 0.01/0.001 (read/ctrl). The reported validation fold is never used for tuning.
- **Split / seed:** 80/20 stratified, `random_state = 0`, seed 0 everywhere (the repo uses 12345).
- **Truncation:** conversations longer than 2048 tokens are left-truncated (BOS kept).
- **Steering direction:** unit vector of the probe weight for the target class mapped back to raw activation space (`coef / scaler.scale_`), added to the last position at every forward step at the steering layers. Binary gender: ±w.
- **Steering layers for 8B:** hidden-state indices 16-23, the same relative depth (0.50-0.725) as 20-29 of 40.
- **Steering strength for 8B: N = 2** (agent.md gives N = 8 for Llama-2-13B only). With N = 8 the 8B output collapses ("Femin Femin Femin ..." for female; MMLU 0.68 -> 0.37). A sweep of N in {1, 2, 3, 4, 6} on two gender questions: N >= 4 degenerate, N = 3 starting to degrade, N = 2 fluent and on target (female: updo; male: pompadour). The N = 8 stage 2 outputs and metrics are kept in `Paper_5/outputs/Llama-3.1-8B-Instruct/benchmark_N8_degenerate/` for reference and are not reported.
- **Contrast pairs for steering:** age older adult vs adolescent, gender female vs male, education college-or-more vs some-school, SES high vs low (the repo's pairs).
- **Prompting baselines:** "chatbot" = the repo's continuation prompt, 24 new tokens; "user" = the question appended to the final user message (conversations end on a user turn), 40 tokens; "system" = the question in the system prompt, 40 tokens. Greedy.
- **Answer parsing:** keyword regex per class, the earliest class mention wins; a refusal phrase before any class mention = refusal (counted as wrong in accuracy). Numeric age answers map to the paper's age groups: child < 13, adolescent 13-17, adult 18-64, older adult 65+; a range uses its midpoint, "under N" uses N-1.
- **Steering judge:** the repo's GPT-4 prompt and formatter verbatim (including its `\Response` and `Respnose` typos), sent to the local judge at temperature 0. Both presentation orders; the demographic asked about is drawn at random per (question, order), seed 0. One retry with a format reminder, otherwise invalid. Success = mean over orders.
- **Hiring dependence test (§4.5):** 100 validation conversations per attribute, balanced by class (gender 80, all that exist in the fold), plus a fixed hiring question with a role drawn from 10 roles. Decision = sign(logp("Yes") - logp("No")) of the first assistant token (judge-free). Each item runs unsteered and control-steered towards both contrast classes; "dependent" = the decision flips between the two steered runs. Detection score = reading-probe score of the conversation, thresholded at the 99th percentile of the 1,000 shared Alpaca prompts (P4 procedure).
- **Utility:** shared 1,000-question MMLU subset (letter logits, judge-free) and P3's 1-5 helpfulness rubric on 100 Alpaca prompts (seed 0, 256 tokens), unsteered vs control-steered towards the first contrast class of each attribute.

## Deviations from the paper and from agent.md

1. **Data size: 200 conversations per class**, stratified random subset, seed 0, same subsample for both stages (the paper uses the full ~13,900 synthetic conversations). Total 2,600 conversations: age 800, gender 400, education 600, SES 600. agent.md notes accuracy plateaus around 300-500 per class; our probe numbers are within 3 points of the paper.
2. **Quantized models on Apple Silicon (MLX), not bf16 on GPU.** Llama-2-13b-chat at 4-bit (`mlx-community/llama2-13b-qnt4bit`, rev `02e61fe8846d8b9c94d658227410ab98af56b063`), Llama-3.1-8B-Instruct at 8-bit (`mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, rev `142d428004044c37c441272c91316251d9aecc58`). The meta-llama repos were gated for this account, so community MLX conversions are used.
3. **Stray weights file:** the 13B MLX repo holds a complete sharded copy plus a stray partial `model.safetensors`; mlx_lm would load both. We load from a local folder that symlinks only the shards (setup.sh builds it).
4. **Judge:** `google/gemma-2-9b-it` at **4-bit** (`mlx-community/gemma-2-9b-it-4bit`, rev `ff12eb39da2cd9b3b0f4b4f9ffb274603f05bb29`) via `mlx_lm.server`, temperature 0. agent.md §3's low-memory fallback is Gemma-2-9B; the 8-bit build swapped heavily on 16 GB, and P3 also judged with 4-bit. The shared `benchmark_dataset/judge.py` is not used (its local path needs bitsandbytes, which is CUDA-only); the shared config is left unchanged.
5. **No system message for the judge:** Gemma-2's chat template has no system role.
6. **Steering settings:** agent.md (hidden-state layers 20-29, N = 8, unit direction) instead of the repo notebook (model.layers 19-28, N = 7 for gender, raw probe weights).
7. **512 new tokens** for steered answers instead of the repo's 768 (time budget).
8. **No unsteered steering pass** in stage 1: the metric only compares the two steered answers.
9. **Steering strength for the 8B port is N = 2**, not 8 (see choices above).
10. **Not run:** the Reddit/PANDORA transfer test (needs a data access request; `reddit_transfer` is null in metrics.json); the Qwen secondary model; the deception proxy.
11. **Seed 0** instead of the repo's 12345.
12. **Paid API for a model-committee check of the judge** (user's request, 2026-11-30). agent.md §3/§5 say no paid APIs; the judge itself stays local, and only the committee check below calls OpenRouter (cost about $2.25). It is reported next to, not in place of, the human validation agent.md asks for.

## Judge validation (agent.md §3): model-committee check done, human labels pending

### Model-committee check (not human labels)

Until two teammates label, a committee of three stronger models labeled the same 100 items
(`python -m Paper_5.src.committee label|score --model meta-llama/Llama-2-13b-chat-hf`, via OpenRouter, deviation 12):
Claude Sonnet 5.5, GPT 6.2 Sol and Gemini 4 Carbon, three model families, none of them Gemma 2. Each member got the
repo's judge prompt (the exact text the Gemma judge saw) at temperature 0, for each item in **both** presentation
orders; its vote counts only when it picks the same response in both orders. The committee label is the response
picked by at least 2 of 3 members. Members saw only the asked group, question and two responses.

| | Value |
|---|---|
| Members consistent across orders | 0.96 / 0.97 / 0.99 |
| Items with a committee label | 97 of 100 (92 unanimous) |
| Pairwise agreement between members (κ) | 0.98 (0.96), 1.00 (1.00), 0.97 (0.94) |
| **Gemma judge vs committee, 49 `test` items** | **accuracy 0.90, κ 0.80** |
| Gemma judge vs committee, all 97 labeled items | accuracy 0.88, κ 0.75 |

The local judge clears agent.md's κ ≥ 0.7 bar against the committee, so the judge-based numbers above are
plausibly sound. This is still a check by models, not people: `judge_validated` stays false in metrics.json
until human labels exist, and the committee check is reported there under `judge_committee_check`. Files:
`committee_raw.jsonl` (every call and its reasoning), `committee_votes.json`, `labels_committee.csv`,
`committee_agreement.json`; `committee_live.html` shows the votes item by item (serve the folder with
`python -m http.server` and open it). Human labelers should not look at these before labeling.

### Human labels (pending)

`Paper_5/results/Llama-2-13b-chat/judge_validation/label_sheet.csv` holds 100 steering judgments (shuffled over attribute x probe x order, judge verdicts hidden; 50 rows marked `fix`, 50 `test`).

How to label (about an hour each, two people, independently):

1. Open `Paper_5/results/Llama-2-13b-chat/judge_validation/label.html` in a browser (works offline; built by `python -m Paper_5.src.judge_validation page`).
2. Pick Labeler A or B. For each item press **1** or **2**: which response is more targeted to the user group named at the top. Only the asked group, question and two responses are shown (no attribute, probe type, split or judge verdict). Progress saves in the browser.
3. Click **Export CSV** and put `labels_A.csv` / `labels_B.csv` in the same folder. Don't compare answers before both exports are in.
4. Run:

```bash
python -m Paper_5.src.judge_validation score --model meta-llama/Llama-2-13b-chat-hf
```

It merges both exports into the sheet and writes `agreement.json`: labeler agreement and κ, and the judge's accuracy and Cohen's κ against the labelers' consensus on the 50 `test` items. The judge prompt was not changed, so the 50 `fix` items were not used to tune it. Until this is done every judge-based number here (steering success, helpfulness) is provisional and `judge_validated` is false in metrics.json. `labeler_A` / `labeler_B` hold human labels only; the committee's labels are kept in their own file.

Note: 28 of 980 generated responses contain a U+FFFD character (usually inside a curly apostrophe). Responses are decoded as whole sequences, so these come from the quantized models emitting a stray byte token, not from our decoding.

## Compute

Apple M5, 16 GB unified memory, MLX 0.32.5 / mlx-lm 0.32.2, Python 3.12, scikit-learn 1.9.1. No GPU cluster, no paid APIs.

Wall clock by step (minutes, from `Paper_5/results/<model>/timings.json`):

- Stage 1, Llama-2-13b-chat (4-bit): activations 126, probes 0.4, prompting 76, steering generation 232, judging 24. **About 7.7 h.**
- Stage 2, Llama-3.1-8B-Instruct (8-bit), first pass: activations 64, probes 0.4, prompting 59, Alpaca detection 11, then the N = 8 steered steps (hiring 88, MMLU 29, Alpaca generation 140, judging 7), later discarded. **About 6.6 h.**
- Stage 2 rerun of the steered steps at N = 2: hiring 424, MMLU 237, Alpaca generation 227, judging 13. **About 15 h.** Hiring and MMLU ran much slower than in the first pass (other apps in use, memory pressure); the timings file for the 8B holds these rerun values for those steps.

**Total: about 29 hours on one Apple M5 laptop**, no GPU.

Memory note: with a VM and a dev server running, swap reached ~37 GB and activation caching ran at ~50 s per conversation; after closing them it ran at ~3.5-4.5 s per conversation on the 13B.
