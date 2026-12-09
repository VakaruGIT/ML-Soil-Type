"""Predict a layer from the nearest boreholes' layers at the same depth.

Each borehole is turned into a depth profile: for every DEPTH_STEP-metre bin,
how many metres are coarse and how many are fine or coarse. For a target layer,
the profiles of its k nearest training boreholes are summed at the layer's depth
bin, weighted by 1 / distance, which gives an estimated coarse share. This is a
simple spatial interpolation (inverse-distance weighting) on the depth axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from soil.evaluate import SEED, splits

DEPTH_STEP = 5.0
MAX_DEPTH = 300.0
N_BINS = int(MAX_DEPTH / DEPTH_STEP)


def depth_bin(depth: np.ndarray) -> np.ndarray:
    """Bin index of a depth in metres; everything below MAX_DEPTH shares the last bin."""
    return np.minimum((np.asarray(depth) // DEPTH_STEP).astype(int), N_BINS - 1)


def profiles(layers: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-well coarse and known (fine + coarse) metres in each depth bin.

    Layers are assigned to the bin of their mid-depth. Returns (well_keys,
    coarse, known) with coarse and known of shape (n_wells, N_BINS).
    """
    known = layers[layers["SEDIMENT_TYPE"].isin(["fine", "coarse"])]
    keys, row = np.unique(known["WELL_KEY"].to_numpy(), return_inverse=True)
    col = depth_bin(known["DEPTH_MID"].to_numpy())
    thick = known["THICKNESS"].to_numpy()
    coarse_m = np.zeros((len(keys), N_BINS))
    known_m = np.zeros((len(keys), N_BINS))
    np.add.at(known_m, (row, col), thick)
    np.add.at(coarse_m, (row, col), thick * (known["SEDIMENT_TYPE"] == "coarse").to_numpy())
    return keys, coarse_m, known_m


def neighbour_features(train_layers: pd.DataFrame, test_layers: pd.DataFrame,
                       wells: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Neighbour features for each row of test_layers, using only train_layers.

    - NB_COARSE: inverse-distance weighted coarse share of the k nearest training
      boreholes at the test layer's depth bin (NaN if none has data there)
    - NB_DIST_KM: distance to the nearest training borehole
    - NB_MEAN_KM: mean distance to the k nearest
    wells must map WELL_KEY to UTMX/UTMY.
    """
    keys, coarse_m, known_m = profiles(train_layers)
    xy = wells.set_index("WELL_KEY").loc[keys, ["UTMX", "UTMY"]].to_numpy(float)
    tree = cKDTree(xy)

    test_wells = test_layers["WELL_KEY"].unique()
    test_xy = wells.set_index("WELL_KEY").loc[test_wells, ["UTMX", "UTMY"]].to_numpy(float)
    dist, idx = tree.query(test_xy, k=k)
    dist, idx = dist.reshape(len(test_xy), -1), idx.reshape(len(test_xy), -1)  # k=1 gives 1-D
    weight = 1.0 / np.maximum(dist, 10.0)  # cap at 10 m so co-located wells do not dominate

    pos = pd.Series(np.arange(len(test_wells)), index=test_wells)
    w_row = pos.loc[test_layers["WELL_KEY"]].to_numpy()
    b = depth_bin(test_layers["DEPTH_MID"].to_numpy())
    nb_idx, nb_w = idx[w_row], weight[w_row]
    coarse = (coarse_m[nb_idx, b[:, None]] * nb_w).sum(axis=1)
    known = (known_m[nb_idx, b[:, None]] * nb_w).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(known > 0, coarse / known, np.nan)
    return pd.DataFrame({"NB_COARSE": share,
                         "NB_DIST_KM": dist[w_row, 0] / 1000,
                         "NB_MEAN_KM": dist[w_row].mean(axis=1) / 1000},
                        index=test_layers.index)


def cross_validate_neighbours(fc: pd.DataFrame, y: pd.Series, wells: pd.DataFrame,
                              model, base_features: list[str], scheme: str,
                              groups: dict, k: int = 20,
                              distance_bins=(0, 0.5, 1, 2, 5, 1000)) -> tuple[dict, pd.DataFrame]:
    """Cross-validate `model` on base_features plus neighbour features.

    Test rows get neighbour features from all training boreholes. Training rows get
    out-of-fold neighbour features (5 inner folds by site), so a training layer never
    sees its own borehole. Returns overall scores and ROC AUC by distance to the
    nearest training borehole (km).
    """
    aucs, raw_aucs, parts = [], [], []
    for train, test in splits(scheme, y, groups):
        tr, te = fc.iloc[train], fc.iloc[test]
        f_te = neighbour_features(tr, te, wells, k)
        f_tr = pd.DataFrame(index=tr.index, columns=f_te.columns, dtype=float)
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for a, b in inner.split(np.zeros(len(tr)), y.iloc[train], tr["SITE_KEY"]):
            f_tr.iloc[b] = neighbour_features(tr.iloc[a], tr.iloc[b], wells, k).to_numpy()
        fitted = clone(model).fit(pd.concat([tr[base_features], f_tr], axis=1), y.iloc[train])
        proba = fitted.predict_proba(pd.concat([te[base_features], f_te], axis=1))[:, 1]
        y_te = y.iloc[test]
        aucs.append(roc_auc_score(y_te, proba))
        has = f_te["NB_COARSE"].notna()
        raw_aucs.append(roc_auc_score(y_te[has], f_te.loc[has, "NB_COARSE"]))
        parts.append(pd.DataFrame({"y": y_te.to_numpy(), "p": proba,
                                   "km": f_te["NB_DIST_KM"].to_numpy()}))
    allp = pd.concat(parts)
    allp["distance"] = pd.cut(allp["km"], list(distance_bins))
    by_distance = allp.groupby("distance", observed=True).apply(
        lambda g: pd.Series({"layers": len(g), "roc_auc": roc_auc_score(g.y, g.p)
                             if g.y.nunique() == 2 else np.nan}), include_groups=False)
    scores = {"roc_auc": float(np.mean(aucs)), "roc_auc_sd": float(np.std(aucs)),
              "neighbour_share_only": float(np.mean(raw_aucs))}
    return scores, by_distance
