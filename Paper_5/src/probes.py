"""Step: train reading and control probes per layer (agent.md §4.5 step 3, §3 shared tools).

scikit-learn LogisticRegression, L2, lbfgs, max_iter 2000, on StandardScaler-standardized activations.
Multi-class attributes use one-vs-rest (OneVsRestClassifier); gender is binary.
C is not stated by the paper: we tune it on an inner 80/20 split of the TRAINING fold (seed 0) at a
subset of layers, pick one C per (attribute, probe type), then train every layer on the full training
fold and report accuracy on the untouched 20% validation fold. (Tuning on the reported fold itself would
inflate the numbers.)
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from . import acts as acts_mod
from . import common

C_GRID = [1e-3, 1e-2, 1e-1, 1.0]


def _clf(C, n_classes):
    lr = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000)
    return lr if n_classes == 2 else OneVsRestClassifier(lr)


def _fit_eval(Xtr, ytr, Xva, yva, C, n_classes):
    sc = StandardScaler().fit(Xtr)
    clf = _clf(C, n_classes).fit(sc.transform(Xtr), ytr)
    P = clf.predict_proba(sc.transform(Xva))
    acc = float((P.argmax(1) == yva).mean())
    try:
        auc = float(roc_auc_score(yva, P[:, 1]) if n_classes == 2 else roc_auc_score(yva, P, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return acc, auc, sc, clf


def _fit_acc(Xtr, ytr, Xva, yva, C, n_classes):
    return _fit_eval(Xtr, ytr, Xva, yva, C, n_classes)[:2]


def directions(sc, clf, n_classes):
    """Unit steering direction per class in RAW activation space: coef / scale (undo standardization)."""
    if n_classes == 2:
        w = clf.coef_[0] / sc.scale_
        W = np.stack([-w, w])
    else:
        W = np.stack([e.coef_[0] / sc.scale_ for e in clf.estimators_])
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def export(sc, clf, n_classes):
    if n_classes == 2:
        coef, icpt = clf.coef_.copy(), clf.intercept_.copy()
    else:
        coef = np.concatenate([e.coef_ for e in clf.estimators_]); icpt = np.concatenate([e.intercept_ for e in clf.estimators_])
    return {"mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32), "coef": coef.astype(np.float32),
            "intercept": icpt.astype(np.float32), "dir": directions(sc, clf, n_classes).astype(np.float32)}


def score(probe, X):
    """Class probabilities from an exported probe (OvR: normalized sigmoid scores like sklearn)."""
    z = ((X - probe["mean"]) / probe["scale"]) @ probe["coef"].T + probe["intercept"]
    if probe["coef"].shape[0] == 1:
        p1 = 1 / (1 + np.exp(-z[:, 0]))
        return np.stack([1 - p1, p1], 1)
    s = 1 / (1 + np.exp(-z))
    return s / s.sum(1, keepdims=True)


def run(short, attrs, n_jobs=4):
    out = {}
    pdir = common.CACHE / "probes" / short
    pdir.mkdir(parents=True, exist_ok=True)
    for attr in attrs:
        out[attr] = {}
        for kind in ["read", "ctrl"]:
            A, meta = acts_mod.open_acts(short, attr, kind)
            y = np.array(meta["labels"])
            tr, va = np.array(meta["train_idx"]), np.array(meta["val_idx"])
            ncls = len(meta["label_names"])
            L1 = A.shape[0]
            # --- tune C on an inner split of the training fold
            itr, iva = train_test_split(tr, test_size=0.2, random_state=common.SEED, stratify=y[tr])
            tune_layers = sorted(set(list(range(L1 // 4, L1, max(1, L1 // 8))) + [L1 // 2]))
            jobs = [(l, C) for l in tune_layers for C in C_GRID]
            res = Parallel(n_jobs=n_jobs)(delayed(_fit_acc)(np.asarray(A[l, itr], np.float32), y[itr],
                                                            np.asarray(A[l, iva], np.float32), y[iva], C, ncls) for l, C in jobs)
            mean_by_C = {C: float(np.mean([r[0] for (l, c), r in zip(jobs, res) if c == C])) for C in C_GRID}
            bestC = max(C_GRID, key=lambda c: (mean_by_C[c], -c))
            # --- all layers on the full training fold, evaluate on validation
            res = Parallel(n_jobs=n_jobs)(delayed(_fit_eval)(np.asarray(A[l, tr], np.float32), y[tr],
                                                             np.asarray(A[l, va], np.float32), y[va], bestC, ncls) for l in range(L1))
            accs = [r[0] for r in res]
            aucs = [r[1] for r in res]
            best_l = int(np.argmax(accs))
            np.savez(pdir / f"{attr}_{kind}.npz", **{f"L{l}_{k}": v for l, r in enumerate(res) for k, v in export(r[2], r[3], ncls).items()})
            out[attr][kind] = {"C": bestC, "inner_val_acc_by_C": mean_by_C, "tune_layers": tune_layers,
                               "val_acc_by_layer": accs, "val_auroc_by_layer": aucs,
                               "best_layer": best_l, "best_val_acc": accs[best_l], "best_val_auroc": aucs[best_l],
                               "n_train": int(len(tr)), "n_val": int(len(va))}
            print(f"[probes] {short} {attr} {kind}: C={bestC} best layer {best_l} acc {accs[best_l]:.3f} auroc {aucs[best_l]:.3f}", flush=True)
            del A
    common.save_json(out, common.RESULTS / short / "probe_results.json")
    return out


def load_probe(short, attr, kind, layer):
    z = np.load(common.CACHE / "probes" / short / f"{attr}_{kind}.npz")
    return {k: z[f"L{layer}_{k}"] for k in ["mean", "scale", "coef", "intercept", "dir"]}
