"""Cross-validation helpers that respect the borehole structure of the data.

Layers from the same borehole share location, elevation and IS_LITH_HQ, so a
random row split puts near-copies of test rows into training. Three schemes
are compared throughout the notebooks:

- "random":  stratified KFold over rows (the original capstone's setup, leaky)
- "well":    folds by borehole site, so no borehole (or a copy of it exported
             by another source) is in both train and test
- "spatial": folds by the contiguous regions from soil.data.regions; training
             boreholes within BUFFER_KM of any test borehole are dropped, so the
             model is scored on an area with no nearby training data

Metrics are threshold-free (ROC AUC) or prevalence-aware: balanced accuracy uses
the training-fold positive rate as the threshold, not 0.5, so a skewed target
does not turn real signal into "chance".
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from soil.data import SEED

BUFFER_KM = 25
SCHEMES = ("random", "well", "spatial")


def groups_for(df: pd.DataFrame) -> dict:
    """Fold labels for all schemes from a layer or well table."""
    return {"well": df["SITE_KEY"].to_numpy(), "spatial": df["REGION"].to_numpy(),
            "coords": df[["UTMX", "UTMY"]].to_numpy(float)}


def splits(scheme: str, y: pd.Series, groups: dict, k: int = 5):
    """Return an iterator of (train_idx, test_idx) for the named scheme."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}, expected one of {SCHEMES}")
    if scheme != "random" and scheme not in groups:
        raise ValueError(f"groups has no {scheme!r} labels")
    if scheme == "spatial":
        if len(groups.get("coords", ())) != len(y):
            raise ValueError("spatial scheme needs 'coords' with one row per sample")
        if not 2 <= k <= len(np.unique(groups["spatial"])):
            raise ValueError(f"k={k} needs at least {k} regions")
    return _splits(scheme, y, groups, k)


def _splits(scheme, y, groups, k):
    dummy = np.zeros(len(y))
    if scheme == "random":
        yield from StratifiedKFold(k, shuffle=True, random_state=SEED).split(dummy, y)
        return
    g = np.asarray(groups[scheme])
    folds = StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(dummy, y, g)
    if scheme == "well":
        yield from folds
    else:
        coords = groups["coords"]
        for train, test in folds:
            near, _ = cKDTree(np.unique(coords[test], axis=0)).query(
                coords[train], distance_upper_bound=BUFFER_KM * 1000)
            yield train[~np.isfinite(near)], test


def cross_validate(model, X: pd.DataFrame, y: pd.Series, scheme: str,
                   groups: dict, k: int = 5) -> dict[str, float]:
    """Mean ROC AUC and balanced accuracy for a binary target.

    Folds with a single class in train or test are skipped and not counted.
    train_share is the mean share of non-test rows left for training.
    """
    aucs, baccs, kept = [], [], []
    for train, test in splits(scheme, y, groups, k):
        y_train, y_test = y.iloc[train], y.iloc[test]
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            warnings.warn(f"{scheme} fold skipped: one class only", stacklevel=2)
            continue
        fitted = clone(model).fit(X.iloc[train], y_train)
        proba = fitted.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y_test, proba))
        baccs.append(balanced_accuracy_score(y_test, proba >= y_train.mean()))
        kept.append(len(train) / (len(y) - len(test)))
    if not aucs:
        raise ValueError(f"no usable folds for scheme {scheme!r}")
    return {"roc_auc": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs)),
            "balanced_acc": float(np.mean(baccs)), "folds": len(aucs),
            "train_share": float(np.mean(kept))}


def compare_schemes(models: dict, X: pd.DataFrame, y: pd.Series, groups: dict,
                    schemes=SCHEMES) -> pd.DataFrame:
    """Table of cross_validate results, one row per (model, scheme)."""
    rows = []
    for name, model in models.items():
        for scheme in schemes:
            rows.append({"model": name, "split": scheme,
                         **cross_validate(model, X, y, scheme, groups)})
    return pd.DataFrame(rows).round(3)
