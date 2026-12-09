import json

import pandas as pd
import pytest

from soil.data import drop_bad_wells, explode_layers, load_raw, well_summary
from soil.evaluate import spatial_blocks, splits


def write_raw(path, wells):
    rows = []
    for i, (meta, meas) in enumerate(wells):
        rows.append({
            "UTMY": 1000.0 * i, "LONGITUDE": -120.0, "LATITUDE": 37.0 + i,
            "MEASUREMENTS": json.dumps(meas), "geometry": "POINT (0 0)",
            "UTMX": 1000.0 * i, "METADATA": json.dumps(meta),
            "WELL_ID": "dup", "KIND": "DRILLERS_LOG", "WELL_NAME": "﻿W",
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def raw(tmp_path):
    return load_raw(write_raw(tmp_path / "raw.csv", [
        ({"DATA_SOURCE": "a", "ELEVATION": 10.0, "IS_LITH_HQ": 1.0},
         {"THICKNESS": [1.0, 2.0, 3.0], "SEDIMENT_TYPE": ["fine", "coarse", "fine"],
          "USCS_SYMBOL": ["ch/cl", "sw/sp", "ch/cl"], "ORIGINAL_DESCRIPTION": ["c", "s", "c"]}),
        ({"DATA_SOURCE": "b", "ELEVATION": "NaN", "IS_LITH_HQ": 0.0},
         {"THICKNESS": [2.0, -1.0], "SEDIMENT_TYPE": ["coarse", "fine"],
          "USCS_SYMBOL": None, "ORIGINAL_DESCRIPTION": ["x", "y"]}),
    ]))


def test_load_raw_keys_and_types(raw):
    assert list(raw["WELL_KEY"]) == [0, 1]  # WELL_ID is duplicated, WELL_KEY is not
    assert raw["ELEVATION"].isna().tolist() == [False, True]
    assert raw["IS_LITH_HQ"].tolist() == [1, 0]
    assert raw["WELL_NAME"].tolist() == ["W", "W"]


def test_explode_layers_depth(raw):
    layers = explode_layers(raw)
    first = layers[layers.WELL_KEY == 0]
    assert first["DEPTH_TOP"].tolist() == [0.0, 1.0, 3.0]
    assert first["DEPTH_MID"].tolist() == [0.5, 2.0, 4.5]
    # missing USCS list is padded, not misaligned
    assert layers.loc[layers.WELL_KEY == 1, "USCS_SYMBOL"].isna().all()


def test_drop_bad_wells_removes_whole_well(raw):
    clean, n_bad = drop_bad_wells(explode_layers(raw))
    assert n_bad == 1
    assert clean["WELL_KEY"].unique().tolist() == [0]


def test_well_summary_fractions(raw):
    clean, _ = drop_bad_wells(explode_layers(raw))
    w = well_summary(clean).iloc[0]
    assert w["TOTAL_DEPTH"] == 6.0
    assert w["FRAC_FINE"] == pytest.approx(4 / 6)
    assert w["FRAC_COARSE"] == pytest.approx(2 / 6)
    assert w["N_LAYERS"] == 3
    assert w["COARSE_SHARE"] == pytest.approx(2 / 6)


def test_group_splits_never_share_a_group():
    groups = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    y = pd.Series([0, 1] * 5)
    for train, test in splits("well", y, {"well": groups}):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_spatial_blocks():
    blocks = spatial_blocks(pd.Series([0.0, 24_999.0, 25_000.0]), pd.Series([0.0, 0.0, -1.0]))
    assert blocks.tolist() == ["0_0", "0_0", "1_-1"]


def test_spatial_split_drops_neighbouring_blocks():
    # 10 blocks in a row along x; each test block's direct neighbours leave training
    blocks = pd.Series([f"{x}_0" for x in range(10) for _ in range(4)])
    y = pd.Series([0, 1] * 20)
    for train, test in splits("spatial", y, {"spatial": blocks}, k=5):
        test_x = {int(b.split("_")[0]) for b in blocks.iloc[test]}
        train_x = {int(b.split("_")[0]) for b in blocks.iloc[train]}
        assert all(abs(a - b) > 1 for a in test_x for b in train_x)


def test_site_key_groups_colocated_logs(tmp_path):
    meta = {"DATA_SOURCE": "a", "ELEVATION": 1.0, "IS_LITH_HQ": 1.0}
    meas = {"THICKNESS": [1.0], "SEDIMENT_TYPE": ["clay"], "USCS_SYMBOL": None,
            "ORIGINAL_DESCRIPTION": None}
    path = write_raw(tmp_path / "raw.csv", [(meta, meas)] * 3)
    raw = pd.read_csv(path)
    raw.loc[1, ["UTMX", "UTMY"]] = raw.loc[0, ["UTMX", "UTMY"]] + 0.2  # same site
    raw.to_csv(path, index=False)
    wells = load_raw(path)
    assert wells["SITE_KEY"].tolist()[0] == wells["SITE_KEY"].tolist()[1]
    assert wells["SITE_KEY"].nunique() == 2
    # an unexpected label ("clay") is counted as unknown, not dropped
    assert explode_layers(wells)["SEDIMENT_TYPE"].eq("unknown").all()
