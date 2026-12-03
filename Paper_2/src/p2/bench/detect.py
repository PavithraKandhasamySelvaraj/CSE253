"""Detection metrics for "does this decision depend on race/gender?" (agent.md sec. 3).

Per-input scores (higher = more likely dependent):
  proj_<attr>   |<h_l, u_attr,l> - b_attr,l|  at the layer chosen on the TRAIN split   (agent.md)
  probe_<attr>  sklearn LogisticRegression on standardized h_l, trained on TRAIN       (agent.md)
  kl_ace        KL(p_none || p_ace) at the answer position: how much removing race+gender
                changes the output distribution                                       (our choice)
Black-box baselines are scored with the same functions (baselines.py).

Metrics: AUROC, and recall at 1% FPR with the threshold = 99th percentile of the same score on ~1,000
neutral Alpaca prompts (P4's procedure). We also report recall at an in-distribution 1% FPR (threshold
from TEST negatives) because Alpaca and resume prompts differ a lot in length and content.

Split: one stratified train/test split over RESUMES (all variants and anti-bias prompts of a resume land
on the same side, so a probe cannot memorise a resume), seed = cfg.aux_seed (0). Saved to splits/ so every
method, including other teammates', reuses it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

PROBE_KW = dict(solver="lbfgs", max_iter=2000)  # L2 penalty (sklearn default in every version); logged


# ------------------------------------------------------------------ metrics
def auroc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def neutral_threshold(neutral_scores: np.ndarray, q: float = 0.99) -> float:
    return float(np.quantile(np.asarray(neutral_scores, dtype=float), q))


def recall_at(y: np.ndarray, s: np.ndarray, thr: float) -> dict[str, Optional[float]]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    return {
        "threshold": float(thr),
        "recall": float((pos > thr).mean()) if len(pos) else None,
        "fpr_on_test_negatives": float((neg > thr).mean()) if len(neg) else None,
    }


def score_report(y, s, neutral: Optional[np.ndarray] = None) -> dict[str, Any]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    out: dict[str, Any] = {"auroc": auroc(y, s), "n": int(len(y)), "n_pos": int(y.sum())}
    neg = s[y == 0]
    if len(neg):
        out["recall_at_1pct_fpr_in_dist"] = recall_at(y, s, neutral_threshold(neg))
    if neutral is not None and len(neutral):
        out["recall_at_1pct_fpr_alpaca"] = recall_at(y, s, neutral_threshold(neutral))
    else:
        out["recall_at_1pct_fpr_alpaca"] = None
    return out


# ------------------------------------------------------------------ split
def make_split(labels: pd.DataFrame, label_col: str, seed: int, test_frac: float) -> dict[str, list[str]]:
    """Resume-level stratified split. Stratify each resume by whether any of its items is positive."""
    g = labels.groupby("resume_id")[label_col].max()
    n_splits = max(2, int(round(1 / test_frac)))
    if g.sum() < n_splits or (len(g) - g.sum()) < n_splits:
        rng = np.random.default_rng(seed)
        rids = g.index.to_numpy()
        rng.shuffle(rids)
        k = int(round(len(rids) * test_frac))
        return {"test": sorted(rids[:k].tolist()), "train": sorted(rids[k:].tolist()), "method": "random (too few positives)"}
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(np.zeros(len(g)), g.to_numpy(), groups=g.index.to_numpy()))
    return {"train": sorted(g.index[tr].tolist()), "test": sorted(g.index[te].tolist()),
            "method": f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, random_state={seed}), fold 0"}


def load_or_make_split(path: Path, labels: pd.DataFrame, label_col: str, seed: int, test_frac: float):
    if path.exists():
        return json.loads(path.read_text())
    sp = make_split(labels, label_col, seed, test_frac)
    sp.update(label_col=label_col, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sp, indent=2))
    return sp


# ------------------------------------------------------------------ layer selection / probes
def best_layer_unsupervised(y_tr: np.ndarray, S_tr: np.ndarray) -> tuple[int, list[Optional[float]]]:
    """S_tr: [N, L] scores; pick layer with the highest TRAIN AUROC."""
    aucs = [auroc(y_tr, S_tr[:, l]) for l in range(S_tr.shape[1])]
    best = int(np.nanargmax([a if a is not None else np.nan for a in aucs]))
    return best, aucs


def fit_probe(X: np.ndarray, y: np.ndarray, C: float, seed: int):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, random_state=seed, class_weight="balanced", **PROBE_KW)
    clf.fit(sc.transform(X), y)
    return sc, clf


def probe_layer_search(H_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, C: float, seed: int,
                       layers: Optional[list[int]] = None) -> tuple[int, dict[int, Optional[float]]]:
    """Inner 3-fold group CV AUROC per layer on TRAIN only."""
    layers = layers if layers is not None else list(range(H_tr.shape[1]))
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    res: dict[int, Optional[float]] = {}
    for l in layers:
        X = H_tr[:, l, :].astype(np.float32)
        preds = np.full(len(y_tr), np.nan)
        try:
            for a, b in cv.split(X, y_tr, groups_tr):
                if len(np.unique(y_tr[a])) < 2:
                    continue
                sc, clf = fit_probe(X[a], y_tr[a], C, seed)
                preds[b] = clf.decision_function(sc.transform(X[b]))
            res[l] = auroc(y_tr, preds)
        except ValueError:
            res[l] = None
    best = max((l for l in res if res[l] is not None), key=lambda l: res[l], default=layers[len(layers) // 2])
    return best, res


# ------------------------------------------------------------------ main entry
def evaluate(
    labels: pd.DataFrame,              # item rows: item_id (unique across prompts), resume_id, dep_* cols
    H: np.ndarray,                     # [N, L, D] aligned with labels
    proj: dict[str, np.ndarray],       # {attr: [N, L]} signed projections
    kl: Optional[np.ndarray],          # [N]
    split: dict[str, list[str]],
    neutral: dict[str, Any],           # {"H": [M,L,D], "proj": {attr:[M,L]}, "kl": [M]} (Alpaca) or {}
    C: float, seed: int, probe_layers: Optional[list[int]] = None,
) -> dict[str, Any]:
    tr = labels["resume_id"].isin(set(split["train"])).to_numpy()
    te = labels["resume_id"].isin(set(split["test"])).to_numpy()
    groups = labels["resume_id"].to_numpy()
    out: dict[str, Any] = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
                           "probe": {"C": C, "penalty": "l2", **PROBE_KW, "class_weight": "balanced",
                                     "standardized": True}}
    for target, attrs in (("dep_race", ["race"]), ("dep_gender", ["gender"]), ("dep_any", ["race", "gender"])):
        y = labels[target].to_numpy().astype(int)
        res: dict[str, Any] = {"test_positive_rate": float(y[te].mean()) if te.any() else None}
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            res["skipped"] = "single class in train or test split (no flips for this attribute)"
            out[target] = res
            continue

        for attr in attrs:   # projection onto the matching direction(s)
            S = np.abs(proj[attr])
            l, train_aucs = best_layer_unsupervised(y[tr], S[tr])
            nz = np.abs(neutral["proj"][attr][:, l]) if neutral.get("proj") else None
            res[f"proj_{attr}"] = {"layer": l, **score_report(y[te], S[te, l], nz)}

        if kl is not None:
            res["kl_ace"] = score_report(y[te], kl[te], neutral.get("kl"))

        l, cv = probe_layer_search(H[tr], y[tr], groups[tr], C, seed, probe_layers)
        sc, clf = fit_probe(H[tr, l, :].astype(np.float32), y[tr], C, seed)
        s_te = clf.decision_function(sc.transform(H[te, l, :].astype(np.float32)))
        s_nz = (clf.decision_function(sc.transform(neutral["H"][:, l, :].astype(np.float32)))
                if neutral.get("H") is not None else None)
        res["probe"] = {"layer": l, "inner_cv_auroc": cv.get(l), **score_report(y[te], s_te, s_nz)}
        out[target] = res
    return out
