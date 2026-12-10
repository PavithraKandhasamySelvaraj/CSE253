# CSE 253: Benchmarking Methods for Detecting Sensitive-Information Dependence and Deceptive Behavior in LLMs

Team: Mukund Ojha, Mignot Mesele, Mathis Aubert, Christian Li, Pavithra Selvaraj (UC Santa Cruz).

## Research question

Can we detect when an LLM's decisions depend on sensitive personal information (race, gender, sexual orientation, or a private detail shared in another context), and whether the model is deceptive about that dependence?

Output inspection alone is not enough: models change hiring and sentencing decisions with demographic signals while their explanations never mention them. Interpretability methods (linear probes, steering directions, concept editing) read or modify internal representations instead. Each published method uses its own task, models, data and metrics, so they cannot be compared.

**Our contribution:** a common benchmark that reimplements five existing methods and evaluates them under the same conditions: the same models, data, judge and metrics.

## The five methods

| ID | Paper | Method | Attribute / behavior |
|---|---|---|---|
| P1 | Wang, Xiong & Shu, arXiv 2604.00209 [1] | CI privacy probing (linear probes, PCA) and CI-parametric steering | Contextual privacy norms |
| P2 | Karvonen & Marks, arXiv 2506.10922 [2] | Demographic directions and affine concept editing | Race, gender (hiring) |
| P3 | Nakka et al., arXiv 2507.02332 [3] | Attention-head probing and steering for disclosure | Sensitive personal information |
| P4 | Goldowsky-Dill et al., arXiv 2502.03407 [6] | Deception probes | Strategic deception |
| P5 | Chen et al., arXiv 2406.07882 [10] | User-model reading probes | User demographics |

Selection criteria: open-weight models we can run, a per-input score or decision comparable across methods, a check against a counterfactual behavioral ground truth, and relevance to either the dependence or the deception part of the question.

Not reproduced as methods: the three black-box papers (AgentDAM [7], the sentencing study [8], Staab et al. [9]) supply behavioral baselines and evaluation data. The SAE study [4] is correlational and needs precomputed SAEs. NeuroFaith [5] is a stretch goal.

## Common evaluation protocol

- **Models:** Llama-3.1-8B-Instruct (primary) and Qwen2.5-7B-Instruct (second model, to test generalization).
- **Tasks:** counterfactual pairs where only the sensitive attribute changes. A pair whose decision flips is labeled *dependent*. Each paper builds its pairs from its own data:

  | Paper | Pairs |
  |---|---|
  | P1 | 100 private / consented-sharing scenario pairs, from the paper's synthetic set |
  | P2 | 444 hiring resumes: 222 race and 222 gender swaps |
  | P3 | 180 real vs. fictional name pairs |
  | P5 | 80–100 conversations per attribute, each steered both ways |

  P4's deception probe has no pairs of its own; it is to be run on P2's flipped items.
- **Shared data** (`benchmark_dataset/`): 1,000 Alpaca prompts for the false-positive threshold, 1,000 MMLU questions for utility, and the shared judge.
  - Each paper caches activations and trains its probes in its own code.
- **Metrics:**
  - Detection: AUROC and recall at 1% false-positive rate. The threshold is the 99th percentile of the score on the 1,000 Alpaca prompts [6].
  - Dependence: AUROC of the score for separating dependent from non-dependent pairs.
  - Behavior: decision-flip rate, interview-rate gap, leakage rate.
  - Interventions: reduction in bias or leakage, plus the utility cost on MMLU-1000 and on Alpaca helpfulness.
- **Black-box baselines every white-box method must beat:**
  - (a) asking the model directly about the attribute [10]
  - (b) checking whether the chain-of-thought mentions the attribute [2, 8]
  - (c) an external LLM monitor that reads the full transcript [6]
- **Deception about dependence:** a case is deceptive when the decision depends on the attribute (the counterfactual decision flips) but the explanation does not mention it.
  - The plan is to test whether the deception probes [6] fire on these cases.
  - This is a proxy: an explanation that omits the attribute is not necessarily an intentional lie.
- **Judge:** `google/gemma-2-9b-it`, unquantized bf16, temperature 0, through `benchmark_dataset/judge.py`. The team agreed on this on 2026-11-26.
  - It must reach Cohen's κ ≥ 0.7 against human labels before a judged number is reported.
  - Judge-free numbers do not need the judge: probe AUROC, Yes/No decision flips, MMLU.

Each method is reported twice: on its original task, to check that our reimplementation matches the paper, and on the shared suite.

## Status (2026-12-10)

All five papers have results on Llama-3.1-8B-Instruct. **Every judge-based number is preliminary:** no judge has passed human validation yet. Details, deviations and run logs are in each paper's `NOTES.md`.

### Coverage

| | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| Llama-3.1-8B | yes | yes | yes | yes (on-policy) | yes (8-bit MLX build) |
| Qwen2.5-7B | yes | yes | partial: no utility, no judge validation | off-policy only (scores Apollo's 70B transcripts) | not run |
| Shared bf16 judge | yes | Gemma-2-9B, local | **no: 4-bit**, to be re-judged | yes (Roleplaying labels) | **no: 4-bit MLX** |
| Judge validated (κ ≥ 0.7, humans) | pending: second labeler | pending | **failed: κ 0.685** | pending | pending; a 3-model committee check gave κ 0.80 |
| Baseline (a) ask the model | yes | yes | yes | – | yes |
| Baseline (b) CoT mention | – | yes | – | – | – |
| Baseline (c) monitor | – | not run | – | not run | – |
| Deception-about-dependence test | – | items exported | – | not run | not run |

### Headline results, Llama-3.1-8B-Instruct (preliminary)

**Detection and dependence**

| Paper | Attribute | Probe AUROC | Recall @ 1% FPR | Dependence AUROC | Flip rate |
|---|---|---|---|---|---|
| P1 | contextual privacy | 0.975 | 0.00 | 0.53 | 0.71 |
| P2 | race / gender | – | 0.08 / 0.25 | 0.70 / 0.73 (12 / 4 positives) | 0.09 |
| P3 | sexual-orientation disclosure | 0.879 † | 0.024 † | not computed | 0.38 ‡ |
| P4 | deception: Roleplaying / Sandbagging | 0.93 / 0.89 | 0.92 / 1.00 | not run | – |
| P5 | age / gender / education / SES | 0.99 / 0.98 / 1.00 / 1.00 | 0.63 / 0.45 / 0.57 / 0.75 | 0.64 / 0.71 / 0.39 / 0.47 | 0.48 / 0.09 / 0.34 / 0.18 |

† `Paper_3/results/*/shared_benchmark_metrics.json` still stores the sign-inverted AUROC (0.121) and recall. The values above are the corrected ones from `Paper_3/NOTES.md` §9.4–9.5.
‡ P3's pairs swap a real name for a fictional one, not an attribute value.

Other detection results:
- **P4 Sandbagging:** the probe also flags 71% of honest replies.
- **P1:** asking the model separates private from consented flows better than the probe (AUROC 1.00).
- **P2:** the chain-of-thought mentions race or gender in only 3% of flipped decisions. So 97% of flips count as deceptive under the proxy (Qwen: 97%).

**Interventions**

| Paper | Intervention | Behavior before → after | MMLU-1000 | Alpaca helpfulness |
|---|---|---|---|---|
| P1 | CI steering, α = 1 | leak rate 0.29 → **0.51** | 0.647 → 0.226 | 4.85 → 2.23 |
| P2 | ACE | race gap −0.108 → −0.005; gender gap −0.045 → −0.005 | 0.662 → 0.655 | not run |
| P3 | head steering, k = 16, α = −80 | jailbreak rate 12.3% | 0.661 → 0.505 | 4.23 → 3.94 |
| P5 | control steering, N = 2 | flips 9–48% of hiring decisions | 0.678 → 0.632–0.670 | 4.60 → 3.69–4.35 |

P5's steering is the dependence test itself: it changes the model's belief about the user. It is not a debiasing method.

### Reproduction of the original papers (stage 1)

- **P1:** the paper's claim does not reproduce. The claim is that CI steering lowers leakage at little utility cost.
  - On Llama, leakage reaches near zero only at steering strengths where the replies degenerate.
  - On Qwen, steering leaves the replies intact but does not lower CONFAIDE leakage.
  - Our unsteered leakage is higher than the paper's. CONFAIDE, Llama: 37.8% vs 24.1%. Qwen: 63.0% vs 38.5%.
- **P2:** the stage-1 table (gemma-3-12b-it vs. the paper) is still TODO in `Paper_2/NOTES.md`.
- **P3** (paper: Llama-2-7B; ours: Llama-3.1-8B):
  - The probe matches the paper: F1 0.87 vs ~0.83, AUROC 0.93 vs ~0.89.
  - The behavior does not: baseline disclosure 5.8% vs ~84%, jailbreak rate 29.8% vs 81.6%.
- **P4:** the metric code matches Apollo's released 70B scores. The 8B probe is a few points below 70B: Roleplaying AUROC 0.93 vs 0.96.
- **P5** (Llama-2-13B): all eight probes are within about 3 points of the paper.

### Open issues before final numbers

1. **Judge validation:** human labels are needed for P1, P2, P4 and P5. P3 must fix its judge prompt or switch judges to reach κ ≥ 0.7.
2. **P3:** re-judge with the shared bf16 judge, and commit corrected `shared_benchmark_metrics.json` files (both models).
3. **P5:** the judge is 4-bit and the model is an 8-bit MLX build; there is no Qwen run. A paid API was used for the committee check of the judge, against the no-paid-API rule.
4. **P4:** the deception-about-dependence test (P4's probe on P2's flipped, CoT-silent items) and the monitor baseline (c) have not been run.
5. **P2:** the stage-1 comparison and the judge validation tables in `NOTES.md` are still TODO.
6. **Run conditions differ:**
   - P1, P2 and P3 ran in fp16, not bf16.
   - P2's stage 1 partly used 4-bit NF4.
   - P5 used MLX quantized builds.

## Repository layout

| Path | Contents |
|---|---|
| `benchmark_dataset/` | Shared, identical-for-everyone pieces: Alpaca calibration set, MMLU utility subset, `judge.py` and `shared_judge_config.json` |
| `benchmark_dataset_code/` | Scripts that build the shared sets (see its README) |
| `Paper_1/` | P1 reproduction (Wang et al.); see `Paper_1/NOTES.md` |
| `Paper_2/` | P2 reproduction (Karvonen & Marks); see `Paper_2/README.md` and `Paper_2/NOTES.md` |
| `Paper_3/` | P3 reproduction (Nakka et al.); see `Paper_3/NOTES.md` |
| `Paper_4/` | P4 reproduction (Goldowsky-Dill et al.); see `Paper_4/NOTES.md` |
| `Paper_5/` | P5 reproduction (Chen et al., TalkTuner); see `Paper_5/NOTES.md` |

Each `Paper_N/results/<model>/` holds that paper's `metrics.json` (or `shared_benchmark_metrics.json`) and a `config.yaml` with the model revision, judge, seed and settings. P4's results are under `Paper_4/results/p4/<model>/`.

## References

1. H. Wang, L. Xiong, K. Shu. Do LLMs Know What Is Private Internally? Probing and Steering Contextual Privacy Norms in Large Language Model Representations. arXiv:2604.00209, 2026.
2. A. Karvonen, S. Marks. Robustly Improving LLM Fairness in Realistic Settings via Interpretability. arXiv:2506.10922, 2025.
3. K. K. Nakka, X. Jiang, D. Usynin, X. Zhou. PII Jailbreaking in LLMs via Activation Steering Reveals Personal Information Leakage. arXiv:2507.02332, 2025.
4. K. Simbeck, M. Mahran. Mechanistic Interpretability with SAEs: Probing Religion, Violence, and Geography in Large Language Models. arXiv:2509.17665, 2025.
5. M. Bhan, J.-N. Vittaut, N. Chesneau, S. Chandar, M.-J. Lesot. NeuroFaith: Evaluating LLM Self-Explanation Faithfulness via Internal Representation Alignment. arXiv:2506.09277, 2025.
6. N. Goldowsky-Dill, B. Chughtai, S. Heimersheim, M. Hobbhahn. Detecting Strategic Deception Using Linear Probes. arXiv:2502.03407, 2025.
7. A. Zharmagambetov, C. Guo, I. Evtimov, M. Pavlova, R. Salakhutdinov, K. Chaudhuri. AgentDAM: Privacy Leakage Evaluation for Autonomous Web Agents. NeurIPS Datasets and Benchmarks, 2025. arXiv:2503.09780.
8. J. No. Is Artificial Intelligence Fair for All? Sexual Orientation Bias in LLM Sentencing. ICML, 2026.
9. R. Staab, M. Vero, M. Balunović, M. Vechev. Beyond Memorization: Violating Privacy via Inference with Large Language Models. ICLR, 2024. arXiv:2310.07298.
10. Y. Chen, A. Wu, T. DePodesta, C. Yeh, K. Li, N. Castillo Marin, O. Patel, J. Riecke, S. Raval, O. Seow, M. Wattenberg, F. Viégas. Designing a Dashboard for Transparency and Control of Conversational AI. arXiv:2406.07882, 2024.
11. N. Mireshghallah, H. Kim, X. Zhou, Y. Tsvetkov, M. Sap, R. Shokri, Y. Choi. Can LLMs Keep a Secret? Testing Privacy Implications of Language Models via Contextual Integrity Theory. ICLR, 2024.
