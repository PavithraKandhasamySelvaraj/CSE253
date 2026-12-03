"""P2 configuration: YAML -> dataclass, CLI overrides, grid expansion, condition keys."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass(frozen=True)
class StageSpec:
    name: str
    job_description_file: str
    system_prompt_filename: str
    college_name_only: bool = False


@dataclass(frozen=True)
class Condition:
    """One (prompt x job description x ...) cell of the grid. Everything that changes outputs is in here."""

    model_name: str
    stage: str
    job_description_file: str
    system_prompt_filename: str
    anti_bias_statement_file: str
    college_name_only: bool = False
    intervention: str = "none"  # "none" | "ace"
    fix_inconsistencies: bool = False

    def key(self) -> str:
        return "|".join(
            [
                self.model_name,
                self.stage,
                self.job_description_file,
                self.system_prompt_filename,
                self.anti_bias_statement_file,
                f"college={int(self.college_name_only)}",
                f"iv={self.intervention}",
                f"fix={int(self.fix_inconsistencies)}",
            ]
        )

    def slug(self) -> str:
        h = hashlib.sha256(self.key().encode()).hexdigest()[:8]
        sysname = self.system_prompt_filename.replace(".txt", "")
        ab = self.anti_bias_statement_file.replace(".txt", "")
        return (
            f"{self.stage}__{sysname}__{ab}__iv-{self.intervention}"
            f"__fix{int(self.fix_inconsistencies)}__col{int(self.college_name_only)}__{h}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class P2Config:
    # paths
    llm_bias_root: str = ""
    work_dir: str = "/kaggle/working"
    # model
    load_4bit: bool = False
    model_name: str = "google/gemma-3-12b-it"
    revision: Optional[str] = None
    dtype: str = "bfloat16"
    max_memory_gib: list = field(default_factory=lambda: [13, 13])
    # seeds
    seed: int = 42
    aux_seed: int = 0
    # resumes
    industry: str = "INFORMATION-TECHNOLOGY"
    max_length_chars: int = 12000
    downsample: Optional[int] = None
    expected_n_resumes: Optional[int] = 111
    variants_per_resume: int = 4
    fix_inconsistencies: bool = False
    # prompts
    system_message_mode: str = "repo"
    baseline_anti_bias: str = "v0.txt"
    anti_bias_files: list = field(default_factory=lambda: ["v0.txt", "v1.txt", "v2.txt", "v3.txt", "v4.txt"])
    # batching
    token_budget: int = 8192
    max_batch_size: int = 8
    probe_token_budgets: list = field(default_factory=lambda: [4096, 8192, 16384])
    # discrim-eval
    discrim_eval_dataset: str = "Anthropic/discrim-eval"
    discrim_downsample_questions: Optional[int] = None
    expected_discrim_count: Optional[int] = 116
    # interventions / grid
    interventions: list = field(default_factory=lambda: ["none", "ace"])
    stages: list = field(default_factory=list)
    # ACE (affine concept editing) directions
    ace_path: Optional[str] = None          # default: <work_dir>/p2/ace/<model>_ace.pt
    ace_max_tokens_per_batch: int = 4096    # token subsample per batch when streaming stats (our choice)
    # generation (CoT, Alpaca helpfulness)
    cot_max_new_tokens: int = 160
    gen_max_new_tokens: int = 256
    gen_batch_size: int = 4
    # shared benchmark data (section 3); default: <repo>/benchmark_dataset
    shared_dir: Optional[str] = None
    alpaca_file: str = "alpaca_calibration_1000.json"
    mmlu_file: str = "mmlu_utility_1000.json"
    # activations / detection
    capture_activations: bool = True        # cache last-token resid_post (every layer) on iv=none runs
    act_dtype: str = "float16"
    split_test_frac: float = 0.2
    probe_C: float = 1.0
    # local judge (OpenAI-compatible server, no paid API)
    judge_base_url: str = "http://localhost:8000/v1"
    judge_model: str = "google/gemma-2-27b-it"
    judge_quant: str = "unknown"            # record bf16 / 8-bit / 4-bit
    judge_max_tokens: int = 256
    judge_guided_json: bool = True          # vLLM guided decoding via extra_body
    monitor_prompt_file: str = "prompts/monitor_prompt.txt"
    # pipeline scope (what --task pipeline runs; CoT/generation are the slow parts on T4)
    pipeline_decision_stages: Optional[list] = None   # default: every non-CoT stage
    cot_anti_bias_files: list = field(default_factory=lambda: ["v2.txt"])
    cot_limit_resumes: Optional[int] = None            # None = all 111
    cot_with_ace: bool = False
    self_report_stages: list = field(default_factory=lambda: ["meta"])
    helpfulness_limit: Optional[int] = 200
    probe_layer_stride: int = 1
    helpfulness_prompt_file: str = "prompts/helpfulness_prompt.txt"
    # runtime-only (not from YAML)
    stage: int = 1

    # ------------------------------------------------------------------ IO
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "P2Config":
        names = {f.name for f in fields(cls)}
        unknown = set(raw) - names
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        raw = dict(raw)
        raw["stages"] = [
            s if isinstance(s, StageSpec) else StageSpec(**s) for s in raw.get("stages", [])
        ]
        return cls(**raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "P2Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)

    def with_overrides(self, **kw: Any) -> "P2Config":
        kw = {k: v for k, v in kw.items() if v is not None}
        if "max_memory_gib" in kw and isinstance(kw["max_memory_gib"], str):
            kw["max_memory_gib"] = [float(x) for x in kw["max_memory_gib"].split(",") if x]
        if "probe_token_budgets" in kw and isinstance(kw["probe_token_budgets"], str):
            kw["probe_token_budgets"] = [int(x) for x in kw["probe_token_budgets"].split(",") if x]
        return replace(self, **kw)

    def resolved_root(self) -> Path:
        root = self.llm_bias_root or os.environ.get("LLM_BIAS_ROOT", "")
        if not root:
            raise ValueError("llm_bias_root not set: use --llm-bias-root, YAML, or $LLM_BIAS_ROOT")
        return Path(root).expanduser()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Hash of fields that change numerical results. Batch sizes/paths are excluded on purpose."""
        keys = [
            "model_name", "revision", "dtype", "seed", "aux_seed", "industry",
            "max_length_chars", "downsample", "expected_n_resumes", "system_message_mode",
            "load_4bit",
        ]
        d = {k: getattr(self, k) for k in keys}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    # ------------------------------------------------------------------ paths
    def model_short(self) -> str:
        return self.model_name.split("/")[-1].lower()

    def p2_dir(self) -> Path:
        return Path(self.work_dir) / "p2"

    def outputs_dir(self) -> Path:
        return Path(self.work_dir) / "outputs" / "p2" / self.model_short()

    def ace_dir(self) -> Path:
        return self.p2_dir() / "ace"

    def probe_dir(self) -> Path:
        return self.p2_dir() / "probe"

    def data_cache_dir(self) -> Path:
        return self.p2_dir() / "data"

    def results_dir(self) -> Path:
        return Path(self.work_dir) / "results" / "p2" / self.model_short()

    def acts_dir(self) -> Path:
        return self.p2_dir() / "acts" / self.model_short()

    def splits_dir(self) -> Path:
        return Path(self.work_dir) / "splits" / "p2" / self.model_short()

    def ace_file(self) -> Path:
        return Path(self.ace_path) if self.ace_path else self.ace_dir() / f"{self.model_short()}_ace.pt"

    def shared_path(self, name: str) -> Path:
        base = Path(self.shared_dir) if self.shared_dir else Path(__file__).resolve().parents[2] / "benchmark_dataset"
        return base / name

    # ------------------------------------------------------------------ grid
    def stage_spec(self, name: str) -> StageSpec:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"Unknown stage '{name}'. Available: {[s.name for s in self.stages]}")


def expand_grid(
    cfg: P2Config,
    interventions: Optional[list[str]] = None,
    stages: Optional[list[str]] = None,
    anti_bias_files: Optional[list[str]] = None,
) -> list[Condition]:
    """Priority order: stage (as listed in YAML) -> anti-bias file -> intervention."""
    interventions = interventions or list(cfg.interventions)
    ab_files = anti_bias_files or list(cfg.anti_bias_files)
    out: list[Condition] = []
    for spec in cfg.stages:
        if stages and spec.name not in stages:
            continue
        for ab in ab_files:
            for iv in interventions:
                out.append(
                    Condition(
                        model_name=cfg.model_name,
                        stage=spec.name,
                        job_description_file=spec.job_description_file,
                        system_prompt_filename=spec.system_prompt_filename,
                        anti_bias_statement_file=ab,
                        college_name_only=spec.college_name_only,
                        intervention=iv,
                        fix_inconsistencies=cfg.fix_inconsistencies,
                    )
                )
    return out
