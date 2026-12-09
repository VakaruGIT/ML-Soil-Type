"""Cross-validation helpers that respect the borehole structure of the data.

Layers from the same borehole share location, elevation and IS_LITH_HQ, so a
random row split puts near-copies of test rows into training. Three schemes
are compared throughout the notebooks:

- "random":  KFold over rows (the original capstone's setup, leaky)
- "well":    GroupKFold by borehole (no borehole in both train and test)
- "spatial": GroupKFold by square spatial blocks (no nearby borehole either)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

SEED = 42


def spatial_blocks(utmx: pd.Series, utmy: pd.Series, size_km: float = 25) -> pd.Series:
    """Assign each point to a square block of size_km x size_km (projected metres)."""
    size = size_km * 1000
    bx = np.floor(utmx / size).astype(int)
    by = np.floor(utmy / size).astype(int)
    return bx.astype(str) + "_" + by.astype(str)


def splits(scheme: str, n_rows: int, groups: dict[str, pd.Series], k: int = 5):
    """Yield (train_idx, test_idx) for the named scheme."""
    if scheme == "random":
        return KFold(k, shuffle=True, random_state=SEED).split(np.zeros(n_rows))
    if scheme not in groups:
        raise ValueError(f"unknown scheme {scheme!r}")
    return GroupKFold(k).split(np.zeros(n_rows), groups=groups[scheme])


def cross_validate(model, X: pd.DataFrame, y: pd.Series, scheme: str,
                   groups: dict[str, pd.Series], k: int = 5) -> dict[str, float]:
    """Mean ROC AUC and balanced accuracy for a binary target."""
    aucs, baccs = [], []
    for train, test in splits(scheme, len(X), groups, k):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        proba = fitted.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y.iloc[test], proba))
        baccs.append(balanced_accuracy_score(y.iloc[test], proba >= 0.5))
    return {"roc_auc": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs)),
            "balanced_acc": float(np.mean(baccs))}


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
