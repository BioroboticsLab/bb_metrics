# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""The synthetic hive: its draws, its controlled cases and the stage it writes."""

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mosaic.core.track_converter")

import bb_metrics
from bb_metrics import metricsfunctions, tables
from bb_metrics.mosaic import adapter, synthetic

SEED = 20251
GRID_TABLE = "comb_background/annotation_grids/annotation_grids_ds_8.parquet"
# Sum of `hash_pandas_object` over `detections(default_rng(20251))` at the default
# count, on the staged columns without `x_hive` and `y_hive`. The pixel columns
# come from the same walks, so the sum pins the order of the default draws. The
# two hive coordinates are floats from trig calls, which differ in the last bits
# between platforms, so their sums are pinned with a relative tolerance instead.
DEFAULT_ROWS = 5455219
DEFAULT_DIGEST = 18271124275082792247
DEFAULT_X_HIVE_SUM = 96556510.36308287
DEFAULT_Y_HIVE_SUM = -131739012.02118059
HIVE_COORDINATES = ("x_hive", "y_hive")
SMALL = 2


def digest(table: pd.DataFrame) -> int:
    return int(pd.util.hash_pandas_object(table).sum())


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def small() -> pd.DataFrame:
    return synthetic.detections(np.random.default_rng(SEED), two_state_bees=SMALL)


@pytest.fixture(scope="module")
def small_stage(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("stage")
    synthetic.write_stage(root, two_state_bees=SMALL)
    return root


def barcode(table: pd.DataFrame, bee: int) -> pd.DataFrame:
    return table[table["bee_id"] == bee].sort_values("timestamp")


def test_the_same_seed_gives_the_same_table(small):
    again = synthetic.detections(np.random.default_rng(SEED), two_state_bees=SMALL)
    pd.testing.assert_frame_equal(small, again)


def test_the_default_draws_keep_their_order():
    table = synthetic.detections(np.random.default_rng(SEED))
    exact = [c for c in synthetic.COLUMNS if c not in HIVE_COORDINATES]
    assert len(table) == DEFAULT_ROWS
    assert digest(table[exact]) == DEFAULT_DIGEST
    assert table["x_hive"].sum() == pytest.approx(DEFAULT_X_HIVE_SUM, rel=1e-9)
    assert table["y_hive"].sum() == pytest.approx(DEFAULT_Y_HIVE_SUM, rel=1e-9)


def test_the_table_has_the_staged_columns(small):
    assert set(synthetic.COLUMNS) <= set(small.columns)
    assert str(small["timestamp"].dtype) == "datetime64[us, UTC]"
    assert small["timestamp"].min() >= synthetic.START
    assert small["timestamp"].max() < synthetic.END


def test_the_oscillator_has_a_three_bin_gap(small):
    gapped = barcode(small, 101)["timestamp"]
    whole = barcode(small, 102)["timestamp"]

    def in_gap(stamps: pd.Series) -> pd.Series:
        return (stamps >= utc("2025-09-10T23:30")) & (stamps < utc("2025-09-10T23:45"))

    assert not in_gap(gapped).any()
    assert in_gap(whole).any()
    assert (gapped < utc("2025-09-10T23:30")).any()
    assert (gapped >= utc("2025-09-10T23:45")).any()


def test_the_boundary_stepper_steps_across_each_boundary(small):
    rows = barcode(small, 111)
    for edge in ("2025-09-10T22:00", "2025-09-11T00:00"):
        near = rows[
            (rows["timestamp"] > utc(edge) - pd.Timedelta(seconds=1))
            & (rows["timestamp"] < utc(edge) + pd.Timedelta(seconds=1))
        ]
        assert list(near["timestamp"]) == [
            utc(edge) - pd.Timedelta(seconds=0.25),
            utc(edge) + pd.Timedelta(seconds=0.25),
        ]
        assert list(near["x_hive"]) == [10.0, 13.0]
    on_the_hour = rows[rows["timestamp"] == utc("2025-09-10T23:00")]
    assert len(on_the_hour) == 1


def test_the_a_b_a_bee_alternates_cameras_at_a_fixed_spacing(small):
    rows = barcode(small, 112)
    assert len(rows) == 3 * 600
    first = rows.iloc[:3]
    assert list(first["cam_id"]) == [0, 1, 0]
    assert list(first["timestamp"].diff().dropna()) == [pd.Timedelta(seconds=0.3)] * 2


def test_equal_timestamps_are_seen_on_both_cameras(small):
    rows = barcode(small, 113)
    per_instant = rows.groupby("timestamp")["cam_id"].apply(sorted)
    assert len(per_instant) == 600
    assert all(cams == [0, 1] for cams in per_instant)


def test_the_bee_below_the_gate_has_ten_detections_in_one_bin(small):
    rows = barcode(small, 114)
    assert len(rows) == 10
    assert rows["timestamp"].dt.floor("5min").nunique() == 1
    assert set(rows["cam_id"]) == {0}


def test_the_reused_barcode_crosses_utc_midnight(small):
    rows = barcode(small, 115)
    assert rows["timestamp"].min() < utc("2025-09-11T00:00")
    assert rows["timestamp"].max() >= utc("2025-09-11T00:00")


def test_the_untagged_barcode_is_in_no_tag_introduction(small_stage, small):
    tags = pd.read_csv(small_stage / "saved_output/tags/dftags.csv")
    named = np.zeros(len(tags), dtype=bool)
    for barcode_id in (300,):
        named |= (
            (tags["tag_start"] <= barcode_id) & (tags["tag_end"] >= barcode_id)
        ).to_numpy()
    assert not named.any()
    assert len(barcode(small, 300)) > 0


def test_the_tag_table_introduces_barcode_115_again_on_the_second_day(small_stage):
    tags = pd.read_csv(small_stage / "saved_output/tags/dftags.csv")
    again = tags[(tags["tag_start"] == 115) & (tags["tag_end"] == 115)]
    assert list(again["Date"]) == ["2025-09-11"]


def test_camera_one_is_late_in_hour_21_and_absent_in_hour_01(small_stage):
    traj = small_stage / "trajectory_data"
    late = pd.read_parquet(
        traj / "Cam_1_2025-09-10T21_00_00Z--2025-09-10T22_00_00Z.parquet"
    )
    assert late["timestamp"].min() >= utc("2025-09-10T21:07")
    assert (traj / "Cam_0_2025-09-11T01_00_00Z--2025-09-11T02_00_00Z.parquet").exists()
    assert not (
        traj / "Cam_1_2025-09-11T01_00_00Z--2025-09-11T02_00_00Z.parquet"
    ).exists()


def test_write_stage_without_assets_writes_a_stage_the_adapter_accepts(small_stage):
    config = adapter.season_config(small_stage)
    assert config.parent == small_stage
    cfg = adapter.configuration(
        small_stage,
        small_stage / "metrics",
        utc("2025-09-10T21:00"),
        utc("2025-09-10T22:00"),
    )
    assert cfg.traj_outdir == small_stage / "trajectory_data"
    lookup = adapter.grid_lookup(cfg)
    labels = lookup.lookup_labels(
        np.array([0, 1]),
        np.array([utc("2025-09-10T21:00")] * 2),
        np.array([300.0, 300.0]),
        np.array([200.0, 200.0]),
        return_index=True,
    )
    assert (labels >= 0).all()


def test_write_stage_lists_every_file_with_its_digest(small_stage):
    sums = (small_stage / "SOURCE-SHA256SUMS").read_text().splitlines()
    names = {line.split("  ", 1)[1] for line in sums}
    on_disk = {
        str(p.relative_to(small_stage))
        for p in small_stage.rglob("*")
        if p.is_file() and p.name != "SOURCE-SHA256SUMS"
    }
    assert names == on_disk
    assert any(name.startswith("trajectory_data/Cam_0_") for name in names)


def test_write_stage_with_assets_copies_the_one_config_under_its_name(tmp_path):
    source = tmp_path / "source"
    synthetic.write_stage(source, two_state_bees=SMALL)
    (source / adapter.season_config(source).name).rename(source / "other_season.py")
    copy = tmp_path / "copy"
    synthetic.write_stage(copy, assets_from=source, two_state_bees=SMALL)
    assert adapter.season_config(copy).name == "other_season.py"
    assert (copy / "other_season.py").read_bytes() == (
        source / "other_season.py"
    ).read_bytes()
    grids = pd.read_parquet(copy / GRID_TABLE)
    for path in grids["grid_path"]:
        assert (copy / "comb_background/annotation_grids" / Path(path).name).exists()
    assert (copy / "saved_output/calibration/df_px_per_cm.csv").exists()


def test_only_missing_writes_camera_one_of_hour_01_alone(tmp_path):
    assert (
        synthetic.write_stage(tmp_path, two_state_bees=SMALL, only_missing=True) is None
    )
    files = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["Cam_1_2025-09-11T01_00_00Z--2025-09-11T02_00_00Z.parquet"]
    rows = pd.read_parquet(tmp_path / "trajectory_data" / files[0])
    full = synthetic.detections(np.random.default_rng(SEED), two_state_bees=SMALL)
    expected = full[
        (full["cam_id"] == 1) & (full["timestamp"] >= utc("2025-09-11T01:00"))
    ]
    assert len(expected) > 0
    pd.testing.assert_frame_equal(
        rows,
        expected.sort_values(["timestamp", "bee_id"])[synthetic.COLUMNS].reset_index(
            drop=True
        ),
    )


def test_the_stage_feeds_the_metric_code(tmp_path, small_stage):
    start, end = utc("2025-09-10T21:00"), utc("2025-09-10T22:00")
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    cfg = adapter.configuration(small_stage, metrics, start, end)
    bb_metrics.set_config(cfg)
    try:
        cam0 = (
            small_stage
            / "trajectory_data/Cam_0_2025-09-10T21_00_00Z--2025-09-10T22_00_00Z.parquet"
        )
        status = metricsfunctions.datafile_to_metrics(
            "A",
            start,
            end,
            adapter.hour_files(cam0),
            True,
            "5min",
            None,
            5.0,
            False,
            metrics,
            grid_lookup=adapter.grid_lookup(cfg),
        )
        product = tables.load_metrics(
            "5min", cfg, start, end, hives=["A"], use_combined=False
        )
    finally:
        bb_metrics.set_config(None)
    assert status == "written"
    assert len(product) > 0
    assert (product["num_detections"] > 0).all()
    combs = [column for column in product.columns if column.startswith("combhist_")]
    shipped = json.loads(bb_metrics.default_label_config_path().read_text())
    assert combs == [f"combhist_{entry['name']}" for entry in shipped]
    assert product[combs].notna().any().any()


def public_names(module) -> set[str]:
    return {
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (
            (inspect.isfunction(value) and value.__module__ == module.__name__)
            or name.isupper()
        )
    }


def test_synthetic_exposes_its_public_names_only():
    assert public_names(synthetic) == {
        "START",
        "END",
        "FPS",
        "COLUMNS",
        "detections",
        "write_stage",
    }
