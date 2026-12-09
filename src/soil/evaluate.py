"""Cross-validation helpers that respect the borehole structure of the data.

Layers from the same borehole share location, elevation and IS_LITH_HQ, so a
random row split puts near-copies of test rows into training. Three schemes
are compared throughout the notebooks:

- "random":  stratified KFold over rows (the original capstone's setup, leaky)
- "well":    folds by borehole site, so no borehole (or a copy of it exported
             by another source) is in both train and test
- "spatial": folds by 25 km square blocks; training rows in the 8 blocks
             around each test block are dropped as a buffer, so the model never
             sees boreholes within roughly one block of the test area

Metrics are threshold-free (ROC AUC) or prevalence-aware: balanced accuracy uses
the training-fold positive rate as the threshold, not 0.5, so a skewed target
does not turn real signal into "chance".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 42
BLOCK_KM = 25


def spatial_blocks(utmx: pd.Series, utmy: pd.Series, size_km: float = BLOCK_KM) -> pd.Series:
    """Label each point with its square block, "bx_by" (projected metres)."""
    size = size_km * 1000
    bx = np.floor(np.asarray(utmx) / size).astype(int)
    by = np.floor(np.asarray(utmy) / size).astype(int)
    return pd.Series([f"{x}_{y}" for x, y in zip(bx, by)], index=getattr(utmx, "index", None))


def _neighbourhood(blocks: set[str]) -> set[str]:
    """The blocks plus their 8 neighbours."""
    out = set()
    for b in blocks:
        x, y = map(int, b.split("_"))
        out.update(f"{x + dx}_{y + dy}" for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return out


def splits(scheme: str, y: pd.Series, groups: dict[str, pd.Series], k: int = 5):
    """Yield (train_idx, test_idx) for the named scheme."""
    dummy = np.zeros(len(y))
    if scheme == "random":
        yield from StratifiedKFold(k, shuffle=True, random_state=SEED).split(dummy, y)
        return
    if scheme not in groups:
        raise ValueError(f"unknown scheme {scheme!r}")
    g = np.asarray(groups[scheme])
    folds = StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(dummy, y, groups=g)
    for train, test in folds:
        if scheme == "spatial":
            buffer = _neighbourhood(set(g[test]))
            train = train[~np.isin(g[train], list(buffer))]
        yield train, test


def cross_validate(model, X: pd.DataFrame, y: pd.Series, scheme: str,
                   groups: dict[str, pd.Series], k: int = 5) -> dict[str, float]:
    """Mean ROC AUC and balanced accuracy for a binary target.

    Folds whose test part has a single class are skipped for both metrics.
    """
    aucs, baccs = [], []
    for train, test in splits(scheme, y, groups, k):
        y_test = y.iloc[test]
        if y_test.nunique() < 2:
            continue
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        proba = fitted.predict_proba(X.iloc[test])[:, 1]
        threshold = y.iloc[train].mean()
        aucs.append(roc_auc_score(y_test, proba))
        baccs.append(balanced_accuracy_score(y_test, proba >= threshold))
    return {"roc_auc": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs)),
            "balanced_acc": float(np.mean(baccs)), "folds": len(aucs)}


def compare_schemes(models: dict, X: pd.DataFrame, y: pd.Series,
                    groups: dict[str, pd.Series],
                    schemes=("random", "well", "spatial")) -> pd.DataFrame:
    """Table of cross_validate results, one row per (model, scheme)."""
    rows = []
    for name, model in models.items():
        for scheme in schemes:
            rows.append({"model": name, "split": scheme,
                         **cross_validate(model, X, y, scheme, groups)})
    return pd.DataFrame(rows).round(3)
