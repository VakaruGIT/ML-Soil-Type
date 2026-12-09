"""Load the Redivis SedimentTypeLocation table and reshape it.

The raw table has one row per borehole. Each row stores its layers as JSON
lists in MEASUREMENTS and well-level fields (DATA_SOURCE, ELEVATION,
IS_LITH_HQ) as a JSON object in METADATA. This module turns it into:

- a layer table: one row per layer, with depth computed from thickness
- a well table: one row per borehole, with thickness-weighted composition
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "sedimenttypelocation.csv"

SEDIMENT_TYPES = ["fine", "coarse", "rock", "unknown"]
N_REGIONS = 10
SEED = 42


def site_keys(x: np.ndarray, y: np.ndarray, tolerance_m: float = 1.0) -> np.ndarray:
    """Label points so that any two within tolerance_m share a label (transitively)."""
    pairs = cKDTree(np.column_stack([x, y])).query_pairs(tolerance_m, output_type="ndarray")
    n = len(x)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def regions(wells: pd.DataFrame, n_regions: int = N_REGIONS) -> np.ndarray:
    """Contiguous region label per row: k-means on the unique site locations."""
    sites = wells.groupby("SITE_KEY")[["UTMX", "UTMY"]].mean()
    n = min(n_regions, len(sites))
    labels = KMeans(n, n_init=10, random_state=SEED).fit_predict(sites)
    return pd.Series(labels, index=sites.index).loc[wells["SITE_KEY"]].to_numpy()


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read the raw export and unpack METADATA into columns.

    Adds WELL_KEY (row position), because WELL_ID is not unique: the same ID
    appears for two boreholes at different locations.

    Adds SITE_KEY, shared by logs within 1 m of each other. Links chain, so a
    site can span a few metres (the largest spans 2.5 m). Some boreholes were
    exported twice by different sources (for example "Local Agencies" and
    "AECOM (Local Agencies)"), so cross-validation groups by site.

    Adds REGION, one of N_REGIONS contiguous areas (k-means on site locations),
    used as the fold unit for spatial cross-validation in every notebook.
    """
    raw = pd.read_csv(path)
    meta = pd.json_normalize(raw["METADATA"].map(json.loads))
    wells = pd.concat([raw.drop(columns=["METADATA", "geometry"]), meta], axis=1)
    wells.insert(0, "WELL_KEY", np.arange(len(wells)))
    # ELEVATION is stored as the string "NaN" for some sources.
    wells["ELEVATION"] = pd.to_numeric(wells["ELEVATION"], errors="coerce")
    if wells["IS_LITH_HQ"].isna().any():
        raise ValueError("IS_LITH_HQ has missing values; decide how to treat them first")
    wells["IS_LITH_HQ"] = (wells["IS_LITH_HQ"] > 0).astype(int)
    if not np.isfinite(wells[["UTMX", "UTMY"]].to_numpy()).all():
        raise ValueError("UTMX/UTMY have missing values; site keys and regions need them")
    wells["SITE_KEY"] = site_keys(wells["UTMX"].to_numpy(), wells["UTMY"].to_numpy())
    wells["REGION"] = regions(wells)
    wells["WELL_NAME"] = wells["WELL_NAME"].str.lstrip("﻿")
    return wells


def explode_layers(wells: pd.DataFrame) -> pd.DataFrame:
    """One row per layer, ordered top to bottom within each well.

    DEPTH_TOP is the sum of the thicknesses above the layer, DEPTH_MID the
    layer centre. Both are metres below the ground surface.
    """
    meas = wells["MEASUREMENTS"].map(json.loads)
    lengths = meas.map(lambda m: len(m["THICKNESS"])).to_numpy()

    def flat(key: str) -> list:
        out = []
        for m, n in zip(meas, lengths):
            values = m.get(key) or []
            out.extend(values if len(values) == n else [None] * n)
        return out

    layers = pd.DataFrame(
        {
            "WELL_KEY": np.repeat(wells["WELL_KEY"].to_numpy(), lengths),
            "LAYER": np.concatenate([np.arange(n) for n in lengths]),
            "THICKNESS": pd.to_numeric(pd.Series(flat("THICKNESS")), errors="coerce"),
            # Missing or unexpected labels count as unknown, so no thickness is lost.
            "SEDIMENT_TYPE": pd.Series(flat("SEDIMENT_TYPE")).where(
                lambda t: t.isin(SEDIMENT_TYPES), "unknown"),
            "USCS_SYMBOL": flat("USCS_SYMBOL"),
            "ORIGINAL_DESCRIPTION": flat("ORIGINAL_DESCRIPTION"),
        }
    )
    layers["DEPTH_TOP"] = layers.groupby("WELL_KEY")["THICKNESS"].cumsum() - layers["THICKNESS"]
    layers["DEPTH_MID"] = layers["DEPTH_TOP"] + layers["THICKNESS"] / 2

    well_cols = ["WELL_KEY", "SITE_KEY", "REGION", "WELL_ID", "LATITUDE", "LONGITUDE", "UTMX", "UTMY",
                 "KIND", "DATA_SOURCE", "ELEVATION", "IS_LITH_HQ"]
    return layers.merge(wells[well_cols], on="WELL_KEY", how="left")


def drop_bad_wells(layers: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove whole wells that contain a missing or non-positive thickness.

    Dropping single layers would shift the depth of every layer below them,
    so the whole well goes. Returns the cleaned table and the number of
    wells removed.
    """
    bad = layers.loc[~(layers["THICKNESS"] > 0), "WELL_KEY"].unique()
    return layers[~layers["WELL_KEY"].isin(bad)].reset_index(drop=True), len(bad)


def load_layers(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Raw file to clean layer table."""
    layers, _ = drop_bad_wells(explode_layers(load_raw(path)))
    return layers


def well_summary(layers: pd.DataFrame) -> pd.DataFrame:
    """One row per well with thickness-weighted sediment fractions.

    FRAC_<TYPE> is the share of the logged depth classified as that type.
    COARSE_SHARE is coarse / (coarse + fine): it ignores unknown and rock, whose
    share depends on how detailed the log is rather than on the ground.
    """
    share = (
        layers.pivot_table(index="WELL_KEY", columns="SEDIMENT_TYPE",
                           values="THICKNESS", aggfunc="sum", fill_value=0)
        .reindex(columns=SEDIMENT_TYPES, fill_value=0)
    )
    total = layers.groupby("WELL_KEY")["THICKNESS"].sum()
    fractions = share.div(total, axis=0).add_prefix("FRAC_").rename(columns=str.upper)

    first = layers.groupby("WELL_KEY").first()
    wells = first[["SITE_KEY", "REGION", "WELL_ID", "LATITUDE", "LONGITUDE", "UTMX", "UTMY", "KIND",
                   "DATA_SOURCE", "ELEVATION", "IS_LITH_HQ"]].copy()
    wells["N_LAYERS"] = layers.groupby("WELL_KEY").size()
    wells["TOTAL_DEPTH"] = total
    wells["MEAN_THICKNESS"] = wells["TOTAL_DEPTH"] / wells["N_LAYERS"]
    wells = wells.join(fractions)
    known = share["fine"] + share["coarse"]
    wells["COARSE_SHARE"] = (share["coarse"] / known).where(known > 0)
    return wells.reset_index()
