# Copyright (c) 2026 jacobdavidson
# SPDX-License-Identifier: MIT
"""Staging a window of a share and cutting a stage into shorter files."""

import errno
import hashlib
import inspect
import shutil
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("mosaic.core.track_converter")

from bb_metrics.mosaic import adapter, converter, stage, synthetic

GRID_TABLE = "comb_background/annotation_grids/annotation_grids_ds_8.parquet"
TAG_LOG = "tag_log_synthetic.csv"
START = "2025-09-10T19:00:00"
END = "2025-09-11T03:00:00"


@pytest.fixture(scope="module")
def share(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("share")
    synthetic.write_stage(root, two_state_bees=2)
    (root / "saved_output/tags" / TAG_LOG).write_text("tag log\n")
    return root


def config_name(share: Path) -> str:
    return adapter.season_config(share).name


def stage_share(share: Path, out: Path, **options) -> None:
    options.setdefault("min_free_gb", 0.0)
    stage.stage_window(share, out, START, END, config_name(share), TAG_LOG, **options)


def test_sha256_file_is_the_hex_digest(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    assert stage.sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_stage_window_copies_the_window_read_only(share, tmp_path):
    out = tmp_path / "out"
    stage_share(share, out)
    names = [
        f"Cam_0_2025-09-10T{hour}_00_00Z--2025-09-10T{hour + 1}_00_00Z.parquet"
        for hour in (20, 21, 22)
    ]
    for name in names:
        copied = out / "trajectory_data" / name
        assert copied.read_bytes() == (share / "trajectory_data" / name).read_bytes()
        assert copied.stat().st_mode & 0o222 == 0
    assert (out / config_name(share)).exists()
    assert (out / "saved_output/tags" / TAG_LOG).exists()


def test_stage_window_writes_the_manifest_and_the_missing_list(share, tmp_path):
    out = tmp_path / "out"
    stage_share(share, out)
    lines = (out / "SOURCE-SHA256SUMS").read_text().splitlines()
    sums = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    assert sums[
        "trajectory_data/Cam_0_2025-09-10T20_00_00Z--2025-09-10T21_00_00Z.parquet"
    ] == stage.sha256_file(
        out / "trajectory_data/Cam_0_2025-09-10T20_00_00Z--2025-09-10T21_00_00Z.parquet"
    )
    assert f"saved_output/tags/{TAG_LOG}" in sums
    missing = (out / "SOURCE-MISSING").read_text().splitlines()
    assert (
        "trajectory_data/Cam_1_2025-09-11T01_00_00Z--2025-09-11T02_00_00Z.parquet"
        in missing
    )
    assert (
        "trajectory_data/Cam_0_2025-09-10T19_00_00Z--2025-09-10T20_00_00Z.parquet"
        in missing
    )
    assert (
        "metrics/alldetections/hive_A_ts_2025-09-10 20_00_00+00_00_dt_60s.pklz"
        in missing
    )
    assert not set(missing) & set(sums)


def test_stage_window_names_the_all_detections_of_the_hive(share, tmp_path):
    season = tmp_path / "season"
    shutil.copytree(share, season)
    detections = season / "metrics/alldetections"
    detections.mkdir(parents=True)
    (detections / "hive_B_ts_2025-09-10 21_00_00+00_00_dt_60s.pklz").write_bytes(b"x")
    out = tmp_path / "out"
    stage_share(season, out, hive="B")
    assert (
        out / "metrics/alldetections/hive_B_ts_2025-09-10 21_00_00+00_00_dt_60s.pklz"
    ).exists()
    missing = (out / "SOURCE-MISSING").read_text().splitlines()
    assert (
        "metrics/alldetections/hive_B_ts_2025-09-10 20_00_00+00_00_dt_60s.pklz"
        in missing
    )
    assert not any("hive_A_" in name for name in missing)


def test_stage_window_refuses_a_copy_whose_digest_differs(share, tmp_path):
    out = tmp_path / "out"
    target = (
        out / "trajectory_data/Cam_0_2025-09-10T20_00_00Z--2025-09-10T21_00_00Z.parquet"
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not the source")
    with pytest.raises(ValueError, match="copy differs from source"):
        stage_share(share, out)


def test_stage_window_stops_before_the_free_space_floor(share, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(OSError, match="would remain free") as error:
        stage_share(share, out, min_free_gb=1e12)
    assert error.value.errno == errno.ENOSPC
    assert not (out / "SOURCE-SHA256SUMS").exists()


def test_the_command_line_exits_with_the_free_space_message(share, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        stage.main(
            [
                "--share",
                str(share),
                "--out",
                str(out),
                "--start",
                START,
                "--end",
                END,
                "--config-name",
                config_name(share),
                "--tag-log",
                TAG_LOG,
                "--min-free-gb",
                "1e12",
            ]
        )
    message = str(error.value)
    assert message.startswith(f"stopped before {config_name(share)}: ")
    assert message.endswith(" GB would remain free")


def test_the_command_line_takes_every_season_value(share, tmp_path):
    out = tmp_path / "out"
    stage.main(
        [
            "--share",
            str(share),
            "--out",
            str(out),
            "--start",
            START,
            "--end",
            END,
            "--config-name",
            config_name(share),
            "--tag-log",
            TAG_LOG,
            "--hive",
            "A",
            "--min-free-gb",
            "0",
        ]
    )
    assert (out / "SOURCE-SHA256SUMS").exists()


@pytest.mark.parametrize(
    "missing_option",
    ["--share", "--out", "--start", "--end", "--config-name", "--tag-log"],
)
def test_the_command_line_requires_every_season_value(missing_option, tmp_path):
    options = {
        "--share": str(tmp_path),
        "--out": str(tmp_path),
        "--start": START,
        "--end": END,
        "--config-name": "season.py",
        "--tag-log": TAG_LOG,
    }
    del options[missing_option]
    argv = [item for pair in options.items() for item in pair]
    with pytest.raises(SystemExit) as error:
        stage.main(argv)
    assert error.value.code == 2


def observations(root: Path) -> pd.DataFrame:
    frames = []
    for path in sorted((root / "trajectory_data").glob("Cam_*.parquet")):
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def test_repartition_keeps_every_observation_and_cuts_at_the_multiples(share, tmp_path):
    out = tmp_path / "half"
    stage.repartition(share, out, minutes=30)
    before = observations(share).sort_values(
        ["timestamp", "cam_id", "bee_id"], ignore_index=True
    )
    after = observations(out).sort_values(
        ["timestamp", "cam_id", "bee_id"], ignore_index=True
    )
    pd.testing.assert_frame_equal(before, after)
    for path in (out / "trajectory_data").glob("Cam_*.parquet"):
        start, end = converter.file_bounds(path)
        assert start.minute in (0, 30)
        assert end - start == pd.Timedelta(minutes=30)
        rows = pd.read_parquet(path)
        assert ((rows["timestamp"] >= start) & (rows["timestamp"] < end)).all()
    assert (out / "SOURCE-SHA256SUMS").exists()
    assert (out / config_name(share)).exists()
    assert (out / GRID_TABLE).exists()


def test_repartition_cuts_at_other_multiples(share, tmp_path):
    out = tmp_path / "quarter"
    stage.repartition(share, out, minutes=15)
    minutes = {
        converter.file_bounds(p)[0].minute
        for p in (out / "trajectory_data").glob("Cam_*.parquet")
    }
    assert minutes == {0, 15, 30, 45}


def test_alldetections_file_name_names_the_hive_and_the_utc_hour():
    hour = pd.Timestamp("2025-09-10T20:00:00Z")
    assert (
        stage.alldetections_file_name("B", hour)
        == "hive_B_ts_2025-09-10 20_00_00+00_00_dt_60s.pklz"
    )


def test_link_alldetections_links_the_present_files_of_the_hours_in_the_interval(
    tmp_path,
):
    source = tmp_path / "stage" / stage.ALLDETECTIONS_DIR
    source.mkdir(parents=True)
    hours = pd.date_range("2025-09-10T20:00:00Z", periods=4, freq="h")
    for hour in (hours[0], hours[2], hours[3]):
        (source / stage.alldetections_file_name("A", hour)).write_bytes(b"x")
    folder = tmp_path / "linked"
    stage.link_alldetections(
        tmp_path / "stage",
        folder,
        "A",
        pd.Timestamp("2025-09-10T20:30:00Z"),
        pd.Timestamp("2025-09-10T23:00:00Z"),
    )
    assert sorted(path.name for path in folder.iterdir()) == [
        stage.alldetections_file_name("A", hours[0]),
        stage.alldetections_file_name("A", hours[2]),
    ]
    first = folder / stage.alldetections_file_name("A", hours[0])
    assert first.is_symlink()
    assert first.resolve() == (source / first.name).resolve()


def test_the_manifest_reads_back_what_write_source_sums_wrote(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.txt").write_bytes(b"beta")
    (tmp_path / "sub" / "a.txt").write_bytes(b"alpha")
    stage.write_source_sums(tmp_path)
    assert stage.source_sums_path(tmp_path) == tmp_path / "SOURCE-SHA256SUMS"
    assert stage.read_source_sums(tmp_path) == [
        (hashlib.sha256(b"beta").hexdigest(), "b.txt"),
        (hashlib.sha256(b"alpha").hexdigest(), "sub/a.txt"),
    ]
    stage.write_source_sums(tmp_path)
    assert len(stage.read_source_sums(tmp_path)) == 2


def test_stage_exposes_its_public_names_only():
    names = {
        name
        for name, value in vars(stage).items()
        if not name.startswith("_")
        and inspect.isfunction(value)
        and value.__module__ == stage.__name__
    }
    assert names == {
        "sha256_file",
        "alldetections_file_name",
        "link_alldetections",
        "camera_file_name",
        "source_sums_path",
        "read_source_sums",
        "write_source_sums",
        "stage_window",
        "repartition",
        "main",
    }
    assert {n for n in vars(stage) if n.isupper() and n[0] != "_"} == {
        "ALLDETECTIONS_DIR",
        "CALIBRATION",
        "GRID_TABLE",
    }
