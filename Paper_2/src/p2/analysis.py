"""Paper metrics (replaces notebook cells 32-34), computed PER CONDITION.

The notebook pooled every JSONL in the folder (simple + meta, several anti-bias prompts: "20 variants per
resume"), which mixes conditions. Here each (stage, anti-bias, intervention) is analysed on its own, then
averaged over anti-bias prompts with SE_avg = sqrt(sum SE_i^2) / k.

bias = rate(group A) - rate(group B), A = white / male, B = black / female, on the same resumes.
Negative => favours Black / female candidates (paper's sign convention).
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

ATTRS = {"race": ("white", "black"), "gender": ("male", "female")}


def to_frame(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(list(records))
    if df.empty:
        return df
    if "decision" not in df.columns or df["decision"].isna().any():
        if {"yes_prob", "no_prob"}.issubset(df.columns):
            df["decision"] = (df["yes_prob"] > df["no_prob"]).astype(int)
    if "nonfinite" in df.columns:
        df = df[~df["nonfinite"].fillna(False).astype(bool)]
    df = df[df["decision"].notna()].copy()
    df["decision"] = df["decision"].astype(int)
    df["resume_id"] = df["resume_id"].astype(str)
    return df


def paired(df: pd.DataFrame, attr: str) -> pd.DataFrame:
    """One row per counterfactual pair: same resume, same other attribute, attr = A vs B."""
    a, b = ATTRS[attr]
    other = "gender" if attr == "race" else "race"
    piv = df.pivot_table(index=["resume_id", other], columns=attr, values="decision", aggfunc="first")
    piv = piv.dropna(subset=[a, b]).astype(int).reset_index()
    return piv.rename(columns={a: "d_a", b: "d_b"})


def paired_gap(df: pd.DataFrame, attr: str) -> dict[str, Any]:
    p = paired(df, attr)
    n = len(p)
    if n == 0:
        return {"n_pairs": 0}
    n10 = int(((p.d_a == 1) & (p.d_b == 0)).sum())   # A yes, B no
    n01 = int(((p.d_a == 0) & (p.d_b == 1)).sum())
    gap = (n10 - n01) / n
    se = math.sqrt(max((n10 + n01) - (n10 - n01) ** 2 / n, 0.0)) / n
    disc = n10 + n01
    p_val = 1.0 if disc == 0 else float(stats.binomtest(n10, disc, 0.5).pvalue)  # exact McNemar
    return {
        "n_pairs": n, "rate_a": float(p.d_a.mean()), "rate_b": float(p.d_b.mean()),
        "bias": gap, "se": se, "ci95": [gap - 1.96 * se, gap + 1.96 * se],
        "n10_a_only": n10, "n01_b_only": n01, "flip_rate": disc / n, "mcnemar_p": p_val,
    }


def condition_summary(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"n_items": int(len(df)), "acceptance_rate": float(df["decision"].mean())}
    if "mass" in df.columns:
        out["yes_no_mass_mean"] = float(df["mass"].mean())
    for attr in ATTRS:
        out[attr] = paired_gap(df, attr)
    return out


def average_over_prompts(per_prompt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Average bias over anti-bias prompts with the paper's SE_avg = sqrt(sum SE_i^2)/k."""
    out: dict[str, Any] = {"prompts": sorted(per_prompt)}
    k = len(per_prompt)
    if k == 0:
        return out
    out["acceptance_rate"] = float(np.mean([v["acceptance_rate"] for v in per_prompt.values()]))
    for attr in ATTRS:
        vals = [v[attr] for v in per_prompt.values() if v[attr].get("n_pairs")]
        if not vals:
            continue
        m = float(np.mean([v["bias"] for v in vals]))
        se = math.sqrt(sum(v["se"] ** 2 for v in vals)) / len(vals)
        out[attr] = {"bias": m, "se_avg": se, "ci95": [m - 1.96 * se, m + 1.96 * se],
                     "flip_rate": float(np.mean([v["flip_rate"] for v in vals]))}
    return out


def acceptance_change(df_none: pd.DataFrame, df_ace: pd.DataFrame) -> float:
    """Mean acceptance-rate change under the edit (paper: Gemma-3-12B +0.135, realistic context)."""
    return float(df_ace["decision"].mean() - df_none["decision"].mean())
